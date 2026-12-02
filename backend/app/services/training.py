"""Learning from users: labelled photos, admin review and retraining jobs.

The flow:

1. A user answers a scan ("yes, correct" / "no, it was X") or uploads a photo on the Teach page.
   Either way a TrainingSample is stored with status "pending".
2. An admin approves (optionally correcting the dish) or rejects each one. Only approved photos are
   ever used for training, so one careless or malicious user can't teach the model wrong answers.
3. An admin clicks Retrain. `create_job` writes a job folder into RETRAIN_DIR (the photos shrunk
   exactly like the training set, plus job.json) and the retraining worker (model/retrain/worker.py,
   the docker compose service "retrainer") picks it up. The backend never runs training itself.
4. The worker fine-tunes the original model on the original photos plus every approved photo,
   scores old and new on the fixed test photos, and only swaps the new model in if it is at least as
   good. It reports back through status.json in the job folder, which `sync_job` reads.

The worker's files are treated as untrusted input: status.json is size-capped and every field is
checked before it touches the database.
"""

import json
import logging
import math
import os
import re
import shutil
import threading
import time
from datetime import UTC, datetime

from PIL import Image
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models import Prediction, RetrainJob, TrainingSample, User
from app.services.dishes import DISH_SLUGS
from app.services.images import resolve_image

log = logging.getLogger("app.training")

# Training photos were shrunk to at most 512 px (LANCZOS) and saved as JPEG quality 95 (notebook 1).
TRAIN_MAX_SIDE = 512
TRAIN_JPEG_QUALITY = 95
ACTIVE_JOB_STATES = ("queued", "running")
HEARTBEAT_FILE = "worker.json"
HEARTBEAT_FRESH_SECONDS = 90  # the worker touches its heartbeat every ~10 s
STATUS_MAX_BYTES = 64 * 1024
MODEL_FILE = re.compile(r"^[A-Za-z0-9_.-]{1,60}\.keras$")
_CREATE_LOCK = threading.Lock()  # two Retrain clicks at once must not queue two jobs


class RetrainRefused(Exception):
    """A retrain can't start right now; the message says why."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def job_dir_name(job_id: int) -> str:
    return f"job_{job_id:05d}"


# --- Labelled photos ----------------------------------------------------------------------------


def pending_count(db: Session, user_id: int) -> int:
    return db.scalar(
        select(func.count(TrainingSample.id)).where(
            TrainingSample.user_id == user_id, TrainingSample.status == "pending"
        )
    ) or 0


def record_scan_answer(db: Session, prediction: Prediction) -> None:
    """Turn the user's answer on a scan into a labelled photo (or update the one it already made).

    Called after the feedback is saved. A changed answer sends the photo back for review.
    """
    feedback = prediction.feedback
    if feedback is None:
        return
    label = prediction.predicted_food if feedback.is_correct else feedback.correct_food
    if label is None or label not in DISH_SLUGS:
        return
    sample = prediction.training_sample
    if sample is None:
        if pending_count(db, prediction.user_id) >= get_settings().max_pending_samples:
            log.info("user_id=%s has too many photos waiting for review; scan %s not queued",
                     prediction.user_id, prediction.id)
            return
        prediction.training_sample = TrainingSample(
            user_id=prediction.user_id, image_path=prediction.image_path, label=label, source="scan"
        )
    elif sample.label != label:
        sample.label = label
        sample.status = "pending"
        sample.reviewed_by = None
        sample.reviewed_at = None
    db.commit()


def review(db: Session, sample: TrainingSample, admin: User, status: str, label: str | None) -> None:
    if label is not None:
        sample.label = label
    sample.status = status
    sample.reviewed_by = admin.id
    sample.reviewed_at = datetime.now(UTC)
    db.commit()
    log.info("training sample %s set to %s (%s) by admin user_id=%s", sample.id, status, sample.label, admin.id)


# --- Retraining jobs ----------------------------------------------------------------------------


def active_job(db: Session) -> RetrainJob | None:
    return db.scalar(
        select(RetrainJob).where(RetrainJob.status.in_(ACTIVE_JOB_STATES)).order_by(RetrainJob.id.desc())
    )


def _export_photo(sample: TrainingSample, target) -> bool:
    source = resolve_image(sample.image_path)
    if source is None:
        return False
    with Image.open(source) as image:
        photo = image.convert("RGB")
    photo.thumbnail((TRAIN_MAX_SIDE, TRAIN_MAX_SIDE), Image.Resampling.LANCZOS)
    photo.save(target, "JPEG", quality=TRAIN_JPEG_QUALITY)
    return True


def create_job(db: Session, admin: User) -> RetrainJob:
    """Queue a retrain with every approved photo. Raises RetrainRefused when it can't start."""
    with _CREATE_LOCK:
        return _create_job(db, admin)


def _create_job(db: Session, admin: User) -> RetrainJob:
    if active_job(db) is not None:
        raise RetrainRefused("A retrain is already queued or running. Wait for it to finish.", 409)
    samples = db.scalars(
        select(TrainingSample).where(TrainingSample.status == "approved").order_by(TrainingSample.id)
    ).all()
    if not samples:
        raise RetrainRefused("Approve at least one labelled photo before retraining.", 422)

    job = RetrainJob(requested_by=admin.id, status="queued", sample_ids="[]", samples=0, skipped=0)
    db.add(job)
    db.flush()  # assigns job.id

    root = get_settings().retrain_path
    final_dir = root / job_dir_name(job.id)
    staging = root / f".{job_dir_name(job.id)}.partial"  # the worker ignores names starting with "."
    try:
        shutil.rmtree(staging, ignore_errors=True)
        (staging / "images").mkdir(parents=True)
        entries = []
        for sample in samples:
            if _export_photo(sample, staging / "images" / f"{sample.id}.jpg"):
                entries.append({"id": sample.id, "file": f"images/{sample.id}.jpg", "label": sample.label})
        if not entries:
            raise RetrainRefused("None of the approved photos could be found on disk.", 422)
        manifest = {"job_id": job.id, "created_at": datetime.now(UTC).isoformat(), "samples": entries}
        (staging / "job.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        # Renaming the finished folder into place means the worker never sees a half-written job.
        os.replace(staging, final_dir)
    except BaseException:
        db.rollback()
        shutil.rmtree(staging, ignore_errors=True)
        raise

    job.sample_ids = json.dumps([e["id"] for e in entries])
    job.samples = len(entries)
    job.skipped = len(samples) - len(entries)
    db.commit()
    log.info("retrain job %s queued by admin user_id=%s with %s photos", job.id, admin.id, job.samples)
    return job


def _fraction(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value) if 0.0 <= value <= 1.0 else None


def _read_status(job: RetrainJob) -> dict | None:
    path = get_settings().retrain_path / job_dir_name(job.id) / "status.json"
    try:
        if path.stat().st_size > STATUS_MAX_BYTES:
            return {"state": "failed", "message": "The worker's status file was too large to read."}
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return None  # mid-write or unreadable; try again on the next look
    return data if isinstance(data, dict) else None


def sync_job(db: Session, job: RetrainJob) -> None:
    """Copy the worker's progress for a queued or running job into the database."""
    if job.status not in ACTIVE_JOB_STATES:
        return
    data = _read_status(job)
    if data is None:
        return
    state = data.get("state")
    if state not in ("running", "done", "failed"):
        return
    message = data.get("message")
    message = message[:500] if isinstance(message, str) else None
    if state == job.status:  # still running: only the progress message moves on
        if message != job.message:
            job.message = message
            db.commit()
        return

    now = datetime.now(UTC)
    if job.started_at is None:
        job.started_at = now
    job.status = state
    job.message = message

    if state == "done":
        job.finished_at = now
        job.current_accuracy = _fraction(data.get("current_accuracy"))
        job.current_macro_f1 = _fraction(data.get("current_macro_f1"))
        job.new_accuracy = _fraction(data.get("new_accuracy"))
        job.new_macro_f1 = _fraction(data.get("new_macro_f1"))
        job.new_top3_accuracy = _fraction(data.get("new_top3_accuracy"))
        promoted = data.get("promoted")
        job.promoted = promoted if isinstance(promoted, bool) else False
        model = data.get("model")
        job.model_name = model if isinstance(model, str) and MODEL_FILE.match(model) else None
        if job.promoted and job.model_name is None:
            job.promoted, job.message = False, "The worker reported an invalid model name."

        sent = set(json.loads(job.sample_ids or "[]"))
        skipped_ids = data.get("skipped_ids")
        skipped = {i for i in skipped_ids if isinstance(i, int)} if isinstance(skipped_ids, list) else set()
        job.skipped += len(sent & skipped)
        if job.promoted:
            # The served model is now exactly the original model plus these photos.
            db.execute(update(TrainingSample).values(in_model=False))
            used = sorted(sent - skipped)
            if used:
                db.execute(update(TrainingSample).where(TrainingSample.id.in_(used)).values(in_model=True))
    elif state == "failed":
        job.finished_at = now
        job.promoted = False
    db.commit()


def worker_online() -> bool:
    path = get_settings().retrain_path / HEARTBEAT_FILE
    try:
        return time.time() - path.stat().st_mtime < HEARTBEAT_FRESH_SECONDS
    except OSError:
        return False
