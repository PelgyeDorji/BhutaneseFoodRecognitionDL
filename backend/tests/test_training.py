"""Learning from users: labelled photos, admin review, retraining jobs and the worker's replies."""

import json
import os
import shutil
import time

import pytest
from PIL import Image

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.models import TrainingSample
from tests.conftest import jpeg, make_client, register
from tests.test_admin import make_admin

ADMIN_TRAINING_ROUTES = [
    ("get", "/api/admin/training/samples"),
    ("get", "/api/admin/training/overview"),
    ("post", "/api/admin/training/retrain"),
    ("patch", "/api/admin/training/samples/1"),
]


@pytest.fixture(autouse=True)
def clean_retrain_dir():
    root = get_settings().retrain_path
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    yield


def contribute(client, label="momo", photo=None):
    return client.post(
        "/api/training/samples",
        files={"file": ("dish.jpg", photo or jpeg(), "image/jpeg")},
        data={"label": label},
    )


def scan(client):
    response = client.post("/api/predict", files={"file": ("dish.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 201
    return response.json()


def write_status(job_id: int, **status) -> None:
    path = get_settings().retrain_path / f"job_{job_id:05d}" / "status.json"
    path.write_text(json.dumps(status), encoding="utf-8")


# --- Users ----------------------------------------------------------------------------------------


def test_teach_page_upload_is_queued_for_review(user_client):
    response = contribute(user_client, "ema_datshi")
    assert response.status_code == 201, response.text
    sample = response.json()
    assert (sample["label"], sample["label_name"], sample["source"]) == ("ema_datshi", "Ema Datshi", "upload")
    assert (sample["status"], sample["in_model"]) == ("pending", False)
    assert user_client.get(sample["thumb_url"]).status_code == 200

    mine = user_client.get("/api/training/samples").json()
    assert mine["total"] == 1 and mine["items"][0]["id"] == sample["id"]


@pytest.mark.parametrize(
    ("label", "photo", "status"),
    [("not_a_dish", None, 422), ("momo", b"not an image", 422), ("", None, 422)],
)
def test_teach_page_rejects_bad_input(user_client, label, photo, status):
    assert contribute(user_client, label, photo).status_code == status
    with SessionLocal() as db:
        assert db.query(TrainingSample).count() == 0


def test_pending_photos_per_user_are_capped(user_client, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_pending_samples", 2)
    assert contribute(user_client).status_code == 201
    assert contribute(user_client).status_code == 201
    assert contribute(user_client).status_code == 429


def test_users_cannot_see_or_withdraw_each_others_photos(user_client):
    sample = contribute(user_client).json()
    other = make_client()
    register(other, email="pema@example.bt", name="Pema")
    assert other.get(sample["image_url"]).status_code == 404
    assert other.delete(f"/api/training/samples/{sample['id']}").status_code == 404
    assert other.get("/api/training/samples").json()["total"] == 0

    assert user_client.delete(f"/api/training/samples/{sample['id']}").status_code == 204
    assert user_client.get(sample["image_url"]).status_code == 404


def test_answering_a_scan_queues_its_photo_and_a_changed_answer_goes_back_for_review(user_client):
    prediction = scan(user_client)
    user_client.post("/api/feedback", json={"prediction_id": prediction["id"], "is_correct": True})
    [sample] = user_client.get("/api/training/samples").json()["items"]
    assert (sample["source"], sample["label"], sample["status"]) == ("scan", prediction["predicted_food"], "pending")

    admin = make_admin()
    admin.patch(f"/api/admin/training/samples/{sample['id']}", json={"status": "approved"})
    other_dish = "puta" if prediction["predicted_food"] != "puta" else "momo"
    user_client.post(
        "/api/feedback",
        json={"prediction_id": prediction["id"], "is_correct": False, "correct_food": other_dish},
    )
    [sample] = user_client.get("/api/training/samples").json()["items"]
    assert (sample["label"], sample["status"]) == (other_dish, "pending")

    # Deleting the scan withdraws its photo from training too.
    assert user_client.delete(f"/api/history/{prediction['id']}").status_code == 204
    assert user_client.get("/api/training/samples").json()["total"] == 0


# --- Admin review -----------------------------------------------------------------------------


def test_training_admin_routes_refuse_ordinary_users(client, user_client):
    for method, route in ADMIN_TRAINING_ROUTES:
        assert getattr(client, method)(route).status_code == 401
        assert getattr(user_client, method)(route).status_code == 403


def test_admin_approves_with_a_corrected_dish_or_rejects(user_client):
    first, second = contribute(user_client, "momo").json(), contribute(user_client, "puta").json()
    admin = make_admin()

    queue = admin.get("/api/admin/training/samples").json()
    assert queue["total"] == 2 and queue["items"][0]["user"]["email"] == "dorji@example.bt"
    assert admin.get(first["thumb_url"]).status_code == 200

    approved = admin.patch(f"/api/admin/training/samples/{first['id']}", json={"status": "approved", "label": "ting_momo"})
    assert approved.json()["label"] == "ting_momo" and approved.json()["status"] == "approved"
    admin.patch(f"/api/admin/training/samples/{second['id']}", json={"status": "rejected"})
    assert admin.patch(f"/api/admin/training/samples/{second['id']}", json={"status": "approved", "label": "pizza"}).status_code == 422
    assert admin.patch("/api/admin/training/samples/999", json={"status": "approved"}).status_code == 404

    counts = admin.get("/api/admin/training/overview").json()["counts"]
    assert (counts["pending"], counts["approved"], counts["rejected"]) == (0, 1, 1)


# --- Retraining jobs ----------------------------------------------------------------------------


def approved_samples(user_client, admin, n=2, size=(900, 600)):
    ids = []
    for _ in range(n):
        sample = contribute(user_client, "momo", jpeg(size=size)).json()
        admin.patch(f"/api/admin/training/samples/{sample['id']}", json={"status": "approved"})
        ids.append(sample["id"])
    return ids


def test_retrain_needs_approved_photos(user_client):
    admin = make_admin()
    contribute(user_client)  # still pending
    response = admin.post("/api/admin/training/retrain")
    assert response.status_code == 422
    assert not any(get_settings().retrain_path.iterdir())


def test_retrain_writes_a_job_folder_shrunk_like_the_training_photos(user_client):
    admin = make_admin()
    ids = approved_samples(user_client, admin)
    response = admin.post("/api/admin/training/retrain")
    assert response.status_code == 202, response.text
    job = response.json()
    assert (job["status"], job["samples"]) == ("queued", 2)

    folder = get_settings().retrain_path / f"job_{job['id']:05d}"
    manifest = json.loads((folder / "job.json").read_text())
    assert [s["id"] for s in manifest["samples"]] == ids
    assert all(s["label"] == "momo" and s["file"] == f"images/{s['id']}.jpg" for s in manifest["samples"])
    with Image.open(folder / manifest["samples"][0]["file"]) as photo:
        assert max(photo.size) == 512  # 900 x 600 shrunk to the training set's 512 px
    assert not [p for p in get_settings().retrain_path.iterdir() if p.name.startswith(".")]

    # Only one job at a time.
    assert admin.post("/api/admin/training/retrain").status_code == 409


def test_worker_progress_and_a_promoted_model_are_recorded(user_client):
    admin = make_admin()
    ids = approved_samples(user_client, admin, n=3)
    job = admin.post("/api/admin/training/retrain").json()

    write_status(job["id"], state="running", message="Preparing the photos.")
    overview = admin.get("/api/admin/training/overview").json()
    assert overview["active_job"]["status"] == "running"
    assert overview["active_job"]["started_at"] is not None
    write_status(job["id"], state="running", message="Fine-tuning network 2 of 4.")
    assert admin.get("/api/admin/training/overview").json()["active_job"]["message"] == "Fine-tuning network 2 of 4."

    write_status(
        job["id"], state="done", promoted=True, model="final_model_v2.keras", current_accuracy=0.816,
        current_macro_f1=0.795, new_accuracy=0.83, new_macro_f1=0.81, new_top3_accuracy=0.95,
        skipped_ids=[ids[2]], message="Promoted.",
    )
    overview = admin.get("/api/admin/training/overview").json()
    assert overview["active_job"] is None
    done = overview["jobs"][0]
    assert (done["status"], done["promoted"], done["model_name"], done["skipped"]) == ("done", True, "final_model_v2.keras", 1)
    assert done["new_accuracy"] == pytest.approx(0.83)
    assert overview["counts"]["in_model"] == 2
    statuses = {s["id"]: s["in_model"] for s in user_client.get("/api/training/samples").json()["items"]}
    assert statuses == {ids[0]: True, ids[1]: True, ids[2]: False}

    # A finished job frees the queue for the next one.
    assert admin.post("/api/admin/training/retrain").status_code == 202


@pytest.mark.parametrize(
    "status",
    [
        {"state": "done", "promoted": True, "model": "../../etc/passwd", "new_accuracy": 0.9},
        {"state": "done", "promoted": "yes", "model": "x.keras", "new_accuracy": float("nan")},
        {"state": "done", "promoted": True, "model": "final_model_v2.keras", "new_accuracy": 7},
    ],
)
def test_untrusted_worker_replies_cannot_promote_bad_values(user_client, status):
    admin = make_admin()
    approved_samples(user_client, admin, n=1)
    job = admin.post("/api/admin/training/retrain").json()
    path = get_settings().retrain_path / f"job_{job['id']:05d}" / "status.json"
    path.write_text(json.dumps(status, allow_nan=True), encoding="utf-8")

    done = admin.get("/api/admin/training/overview").json()["jobs"][0]
    assert done["status"] == "done"
    if done["promoted"]:
        assert done["model_name"] == "final_model_v2.keras"
    assert done["new_accuracy"] is None or 0 <= done["new_accuracy"] <= 1
    if status["model"] == "../../etc/passwd":
        assert done["promoted"] is False and done["model_name"] is None


def test_garbage_status_file_is_ignored_and_a_failure_is_reported(user_client):
    admin = make_admin()
    approved_samples(user_client, admin, n=1)
    job = admin.post("/api/admin/training/retrain").json()
    path = get_settings().retrain_path / f"job_{job['id']:05d}" / "status.json"
    path.write_text("{not json", encoding="utf-8")
    assert admin.get("/api/admin/training/overview").json()["active_job"]["status"] == "queued"

    write_status(job["id"], state="failed", message="CUDA out of memory")
    failed = admin.get("/api/admin/training/overview").json()["jobs"][0]
    assert (failed["status"], failed["promoted"], failed["message"]) == ("failed", False, "CUDA out of memory")


def test_worker_online_follows_its_heartbeat():
    admin = make_admin()
    assert admin.get("/api/admin/training/overview").json()["worker_online"] is False
    beat = get_settings().retrain_path / "worker.json"
    beat.write_text("{}", encoding="utf-8")
    assert admin.get("/api/admin/training/overview").json()["worker_online"] is True
    old = time.time() - 600
    os.utime(beat, (old, old))
    assert admin.get("/api/admin/training/overview").json()["worker_online"] is False
