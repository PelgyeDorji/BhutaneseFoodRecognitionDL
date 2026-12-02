"""Retraining worker: teaches the model the photos users labelled and admins approved.

Runs in the GPU training image (docker compose service "retrainer", started with
`docker compose --profile retrain up -d retrainer`). It never talks to the database or the
network: the backend writes one folder per job into JOBS_DIR, and this worker answers through a
status.json file in that folder.

For each job it:

1. reads job.json (sample ids, photo files, dish labels) and checks every entry;
2. drops any photo that is a near-duplicate of a test photo (perceptual hash, as in notebook 1),
   so the test score stays an honest check;
3. loads the ORIGINAL model from notebook 2 (`base_model` in model_info.json) and fine-tunes each of
   its networks for a few epochs on the original train + val photos plus every approved photo, with
   the notebook's settings (BatchNorm frozen, class weights, label smoothing, MixUp for
   EfficientNetB0). Starting from the original each time, rather than from the last retrain, keeps
   mistakes from piling up across retrains;
4. scores the new model and the currently served model on the fixed test photos;
5. only if the new one is at least as good on BOTH accuracy and macro-F1, saves it as
   final_model_v<N>.keras and points model_info.json at it. The model service notices the changed
   model_info.json and switches over without a restart.

Photos are deleted from the job folder when the job ends.
"""

import gc
import json
import os
import re
import shutil
import threading
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import imagehash  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from keras import layers  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

JOBS_DIR = Path(os.environ.get("JOBS_DIR", "/jobs"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models"))
SPLITS_DIR = Path(os.environ.get("SPLITS_DIR", "/splits"))
POLL_SECONDS = 10

# Notebook 2's settings (section 9), so a retrain trains the same way the original did.
SEED = 42
LABEL_SMOOTHING = 0.1
MIXUP_ALPHA = 0.2
BATCH_SIZE = 16
ARCH_SETTINGS = {  # by the prefix of each ensemble member's name
    "mobilenetv2": dict(fine_tune_lr=1e-4, use_mixup=False),
    "efficientnetb0": dict(fine_tune_lr=3e-4, use_mixup=True),
}
# The networks are already trained, so a retrain is a short, gentle fine-tune.
EPOCHS = int(os.environ.get("RETRAIN_EPOCHS", "8"))
LR_SCALE = float(os.environ.get("RETRAIN_LR_SCALE", "0.3"))
NEW_PHOTO_REPEAT = 2  # each approved photo is seen twice per epoch, so a handful of them still counts
DUP_HAMMING = 6  # notebook 1: pHash distance <= 6 means "the same photo"
MAX_SAMPLES = 5000
SAMPLE_FILE = re.compile(r"^images/(\d{1,10})\.jpg$")


def log(message: str) -> None:
    print(f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} {message}", flush=True)


def write_json(path: Path, data: dict) -> None:
    # Write then rename, so a reader never sees half a file.
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def heartbeat(state: str) -> None:
    write_json(JOBS_DIR / "worker.json", {"at": datetime.now(UTC).isoformat(), "state": state})


def set_status(job_dir: Path, **status) -> None:
    write_json(job_dir / "status.json", {"updated_at": datetime.now(UTC).isoformat(), **status})


# --- Data -----------------------------------------------------------------------------------------


def split_files(name: str, classes: list[str]) -> tuple[list[str], list[int]]:
    files, labels = [], []
    for index, slug in enumerate(classes):
        for path in sorted((SPLITS_DIR / name / slug).glob("*.jpg")):
            files.append(str(path))
            labels.append(index)
    return files, labels


def read_images(files, labels, size, num_classes) -> tf.data.Dataset:
    # Exactly like notebook 2's read_images: RGB, bilinear resize, float32 in [0, 255], one-hot labels.
    def read(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        return tf.image.resize(img, size, method="bilinear"), tf.one_hot(label, num_classes)

    ds = tf.data.Dataset.from_tensor_slices((np.asarray(files), np.asarray(labels, "int32")))
    return ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).cache()


def mixup(images, labels):
    batch = tf.shape(images)[0]
    g1, g2 = tf.random.gamma([batch], MIXUP_ALPHA), tf.random.gamma([batch], MIXUP_ALPHA)
    lam = g1 / (g1 + g2)
    partner = tf.random.shuffle(tf.range(batch))
    lam_img, lam_lab = tf.reshape(lam, [-1, 1, 1, 1]), tf.reshape(lam, [-1, 1])
    return (images * lam_img + tf.gather(images, partner) * (1 - lam_img),
            labels * lam_lab + tf.gather(labels, partner) * (1 - lam_lab))


def fit_dataset(cached, labels, num_classes, use_mixup: bool) -> tf.data.Dataset:
    weights = tf.constant(
        compute_class_weight("balanced", classes=np.arange(num_classes), y=labels), tf.float32
    )
    ds = cached.shuffle(4096, seed=SEED, reshuffle_each_iteration=True).batch(BATCH_SIZE)
    if use_mixup:
        ds = ds.map(mixup, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (x, y, tf.reduce_sum(y * weights, axis=1)), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def read_job(job_dir: Path, classes: list[str]) -> list[dict]:
    """job.json comes from the backend; check it anyway (known dishes, files inside the job folder)."""
    manifest = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    entries = manifest.get("samples") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries or len(entries) > MAX_SAMPLES:
        raise ValueError("job.json has no usable list of photos")
    samples = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("job.json has a malformed photo entry")
        match = SAMPLE_FILE.match(str(entry.get("file", "")))
        if not match or entry.get("id") != int(match.group(1)) or entry.get("label") not in classes:
            raise ValueError(f"job.json has an invalid photo entry: {entry!r:.200}")
        path = job_dir / entry["file"]
        if not path.is_file():
            raise ValueError(f"missing photo {entry['file']}")
        samples.append({"id": entry["id"], "path": path, "label": classes.index(entry["label"])})
    return samples


def phash(path) -> imagehash.ImageHash:
    with Image.open(path) as image:
        return imagehash.phash(image.convert("RGB"))


def drop_test_duplicates(samples: list[dict], test_files: list[str]) -> tuple[list[dict], list[int]]:
    test_hashes = [phash(f) for f in test_files]
    kept, skipped = [], []
    for sample in samples:
        h = phash(sample["path"])
        if any(h - t <= DUP_HAMMING for t in test_hashes):
            skipped.append(sample["id"])
        else:
            kept.append(sample)
    return kept, skipped


# --- Model ----------------------------------------------------------------------------------------


def members_of(model: keras.Model) -> list[keras.Model]:
    members = [layer for layer in model.layers if isinstance(layer, keras.Model)]
    return members or [model]


def arch_of(member: keras.Model) -> str:
    for prefix in ARCH_SETTINGS:
        if member.name.startswith(prefix):
            return prefix
    raise ValueError(f"don't know how to fine-tune member {member.name!r}")


def unfreeze_except_batchnorm(member: keras.Model) -> int:
    """Notebook 2's fine-tuning setup: every layer trainable (including the pretrained base, which
    is nested inside the member), except BatchNormalization, whose statistics small batches would
    wreck. The base itself was built with training=False. Returns the trainable parameter count."""
    stack = [member]
    while stack:  # parents before children, so a child's own setting is the one that sticks
        layer = stack.pop()
        layer.trainable = not isinstance(layer, layers.BatchNormalization)
        stack.extend(getattr(layer, "layers", []))
    trainable = sum(int(np.prod(w.shape)) for w in member.trainable_weights)
    if trainable < 1_000_000:  # the head alone is ~27k; the unfrozen bases are millions
        raise RuntimeError(f"{member.name}: only {trainable} trainable parameters after unfreezing")
    return trainable


def scores(model: keras.Model, test_ds, y_true: np.ndarray) -> dict:
    probabilities = model.predict(test_ds, verbose=0)
    y_pred = probabilities.argmax(1)
    top3 = np.argsort(probabilities, axis=1)[:, -3:]
    return {
        "accuracy": float(np.mean(y_pred == y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(y_true, top3)])),
    }


def free_memory() -> None:
    keras.backend.clear_session()
    gc.collect()


def run_job(job_dir: Path) -> None:
    job_id = job_dir.name
    set_status(job_dir, state="running", message="Preparing the photos.")
    info = json.loads((MODELS_DIR / "model_info.json").read_text(encoding="utf-8"))
    classes = [str(c) for c in info["class_names"]]
    size = (int(info["input_size"][0]), int(info["input_size"][1]))
    base_name = Path(info.get("base_model", "final_model.keras")).name  # bare names only
    current_name = Path(info["best_model"]).name

    samples = read_job(job_dir, classes)
    test_files, test_labels = split_files("test", classes)
    samples, skipped = drop_test_duplicates(samples, test_files)
    if skipped:
        log(f"{job_id}: skipped {len(skipped)} photo(s) that duplicate test photos")
    if not samples:
        set_status(job_dir, state="done", promoted=False, skipped_ids=skipped,
                   message="Every approved photo was a copy of a test photo, so there was nothing new to learn.")
        return

    pool_files, pool_labels = [], []
    for split in ("train", "val"):
        files, labels = split_files(split, classes)
        pool_files += files
        pool_labels += labels
    for sample in samples:
        pool_files += [str(sample["path"])] * NEW_PHOTO_REPEAT
        pool_labels += [sample["label"]] * NEW_PHOTO_REPEAT
    y_pool = np.asarray(pool_labels)
    log(f"{job_id}: {len(samples)} new photo(s) + {len(y_pool) - len(samples) * NEW_PHOTO_REPEAT} original photos")

    test_ds = read_images(test_files, test_labels, size, len(classes)).map(lambda x, y: x).batch(32)
    y_test = np.asarray(test_labels)

    set_status(job_dir, state="running", message="Scoring the current model.")
    current = keras.models.load_model(MODELS_DIR / current_name, compile=False)
    before = scores(current, test_ds, y_test)
    del current
    free_memory()
    log(f"{job_id}: current model {current_name}: {before}")

    keras.utils.set_random_seed(SEED)
    model = keras.models.load_model(MODELS_DIR / base_name, compile=False)
    cached = read_images(pool_files, pool_labels, size, len(classes))
    steps = int(np.ceil(len(y_pool) / BATCH_SIZE))
    members = members_of(model)
    for i, member in enumerate(members, 1):
        set_status(job_dir, state="running", message=f"Fine-tuning network {i} of {len(members)} ({member.name}).")
        settings = ARCH_SETTINGS[arch_of(member)]
        trainable = unfreeze_except_batchnorm(member)
        member.compile(
            optimizer=keras.optimizers.AdamW(
                keras.optimizers.schedules.CosineDecay(settings["fine_tune_lr"] * LR_SCALE, EPOCHS * steps),
                weight_decay=1e-4,
            ),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        )
        start = time.time()
        before_weights = [w.copy() for w in member.get_weights()]
        member.fit(fit_dataset(cached, y_pool, len(classes), settings["use_mixup"]), epochs=EPOCHS, verbose=0)
        changed = np.mean([np.mean(np.abs(a - b)) for a, b in zip(member.get_weights(), before_weights)])
        log(f"{job_id}: fine-tuned {member.name} ({trainable:,} trainable parameters) in {time.time() - start:.0f} s "
            f"(mean weight change {changed:.2e})")

    set_status(job_dir, state="running", message="Scoring the retrained model.")
    after = scores(model, test_ds, y_test)
    log(f"{job_id}: retrained model: {after}")
    promoted = after["accuracy"] >= before["accuracy"] and after["macro_f1"] >= before["macro_f1"]

    result = {
        "state": "done",
        "promoted": promoted,
        "current_accuracy": before["accuracy"],
        "current_macro_f1": before["macro_f1"],
        "new_accuracy": after["accuracy"],
        "new_macro_f1": after["macro_f1"],
        "new_top3_accuracy": after["top3_accuracy"],
        "skipped_ids": skipped,
    }
    if not promoted:
        set_status(job_dir, **result, model=None,
                   message="The retrained model did not beat the current one on the test photos, so the current one stays.")
        return

    version = int(info.get("version", 1)) + 1
    name = f"final_model_v{version}.keras"
    # A fresh, never-compiled copy holding the new weights: no optimizer state in the file.
    clean = keras.models.load_model(MODELS_DIR / base_name, compile=False)
    clean.set_weights(model.get_weights())
    partial = MODELS_DIR / f"partial_{name}"
    clean.save(partial)
    os.replace(partial, MODELS_DIR / name)

    info.setdefault("base_model", base_name)
    history = info.setdefault("retrain_history", [])  # ("versions" holds the library versions)
    if not history:
        history.append({"version": 1, "model": base_name, "note": "trained in notebook 2"})
    history.append({
        "version": version,
        "model": name,
        "trained_at": datetime.now(UTC).isoformat(),
        "job": job_id,
        "new_photos": len(samples),
        "test_accuracy": after["accuracy"],
        "test_macro_f1": after["macro_f1"],
        "test_top3_accuracy": after["top3_accuracy"],
    })
    info.update(best_model=name, version=version)
    write_json(MODELS_DIR / "model_info.json", info)  # the model service picks this up by itself
    set_status(job_dir, **result, model=name, message=f"Promoted: the app now uses {name}.")
    log(f"{job_id}: promoted {name}")


def next_job() -> Path | None:
    for job_dir in sorted(JOBS_DIR.glob("job_*")):
        if not (job_dir / "job.json").is_file():
            continue
        status = job_dir / "status.json"
        if not status.exists():
            return job_dir
    return None


def fail_interrupted_jobs() -> None:
    # A job left "running" means the worker stopped mid-job (crash, restart, PC shut down).
    for status_file in JOBS_DIR.glob("job_*/status.json"):
        try:
            state = json.loads(status_file.read_text(encoding="utf-8")).get("state")
        except (OSError, ValueError):
            continue
        if state == "running":
            set_status(status_file.parent, state="failed", promoted=False,
                       message="The retraining worker stopped before this job finished. Start a new retrain.")
            shutil.rmtree(status_file.parent / "images", ignore_errors=True)


def main() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    log(f"retraining worker started; GPUs: {len(tf.config.list_physical_devices('GPU'))}")
    fail_interrupted_jobs()
    while True:
        heartbeat("idle")
        job_dir = next_job()
        if job_dir is None:
            time.sleep(POLL_SECONDS)
            continue
        log(f"{job_dir.name}: started")
        done = threading.Event()

        def beat(name: str = job_dir.name) -> None:
            # Keep the heartbeat fresh during long fits, so the admin page shows the worker online.
            while not done.wait(POLL_SECONDS):
                heartbeat(f"training {name}")

        heartbeat(f"training {job_dir.name}")
        threading.Thread(target=beat, daemon=True).start()
        try:
            run_job(job_dir)
        except Exception as exc:  # report every failure to the admin page, keep the worker alive
            traceback.print_exc()
            set_status(job_dir, state="failed", promoted=False, message=f"{type(exc).__name__}: {exc}"[:500])
        finally:
            done.set()
            shutil.rmtree(job_dir / "images", ignore_errors=True)  # users' photos don't linger here
            free_memory()
        log(f"{job_dir.name}: finished")


if __name__ == "__main__":
    main()
