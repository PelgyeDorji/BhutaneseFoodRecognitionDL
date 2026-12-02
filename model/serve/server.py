"""Model service: runs the trained Keras model and returns class probabilities.

The backend cannot import TensorFlow (its Python is too new for TensorFlow, and on Windows Smart App
Control blocks TensorFlow's DLLs), so the model runs here, in its own container, and the backend
calls it over HTTP on 127.0.0.1.

This service never parses image files. The backend has already validated and decoded the upload, and
sends raw RGB pixels (already shrunk to at most MAX_SIDE on the longest side, exactly as notebook 1
shrank the training photos). Here they are resized to the model's input size with the same bilinear
resize the training pipeline used, then classified.

When the retraining worker promotes a new model it rewrites model_info.json; the service notices the
change on the next request, loads the new model next to the old one, and swaps it in. If the new
model can't be loaded, the old one keeps serving.

    GET  /health   -> {"status", "model", "classes", "input_size"}
    POST /predict  body: width * height * 3 bytes (RGB, row-major); headers X-Width, X-Height
                   -> {"model", "classes", "probabilities"}
"""

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/models"))
MAX_SIDE = 512  # the backend never sends a longer side than this (notebook 1's MAX_SIDE)
MIN_SIDE = 16


log = logging.getLogger("model-service")
INFO_FILE = MODEL_DIR / "model_info.json"


@dataclass(frozen=True)
class Served:
    model: keras.Model
    name: str
    classes: list[str]
    input_size: tuple[int, int]
    info_mtime: int


def _info_mtime() -> int:
    return INFO_FILE.stat().st_mtime_ns


def load() -> Served:
    # model_info.json (written by notebook 2, updated by the retraining worker) names the deployed
    # model and its class order.
    mtime = _info_mtime()
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    name = Path(info["best_model"]).name  # a bare file name: never follow a path out of MODEL_DIR
    if not (MODEL_DIR / name).is_file() and info.get("base_model"):
        # A retrained model (final_model_vN.keras) isn't committed to git, so a fresh clone with a
        # model_info.json that names one falls back to the original model it was retrained from.
        fallback = Path(info["base_model"]).name
        log.warning("%s is missing; serving the original model %s instead", name, fallback)
        name = fallback
    model = keras.models.load_model(MODEL_DIR / name, compile=False)  # safe_mode stays on
    classes = [str(c) for c in info["class_names"]]
    size = (int(info["input_size"][0]), int(info["input_size"][1]))
    if model.output_shape[-1] != len(classes):
        raise RuntimeError(f"{name} has {model.output_shape[-1]} outputs but {len(classes)} class names")
    served = Served(model, name, classes, size, mtime)
    _run(served, np.zeros((size[0], size[1], 3), np.uint8))  # warm-up: the first call builds the graph
    return served


LOCK = threading.Lock()  # one prediction at a time keeps memory use flat
RELOAD_LOCK = threading.Lock()


def _run(served: Served, pixels: np.ndarray) -> np.ndarray:
    # Same resize as training (tf.image.resize, bilinear, no antialias), float32 in [0, 255].
    x = tf.image.resize(pixels[None].astype("float32"), served.input_size, method="bilinear")
    with LOCK:
        return served.model(x, training=False).numpy()[0]


SERVED = load()
_seen_mtime = SERVED.info_mtime  # the last model_info.json we tried, loaded or not


def _switch() -> None:
    global SERVED
    try:
        fresh = load()
    except Exception:  # a broken update must not take the service down
        log.exception("could not load the model named in the updated model_info.json; keeping %s", SERVED.name)
        return
    log.warning("switched from %s to %s", SERVED.name, fresh.name)
    SERVED = fresh


def current() -> Served:
    """The served model. A changed model_info.json starts loading the new model in the background;
    the old one keeps answering until the new one is ready, so no request waits for the switch."""
    global _seen_mtime
    try:
        mtime = _info_mtime()
    except OSError:
        return SERVED
    if mtime != _seen_mtime:
        with RELOAD_LOCK:
            if mtime != _seen_mtime:
                _seen_mtime = mtime  # try each version of the file once
                threading.Thread(target=_switch, daemon=True).start()
    return SERVED


app = FastAPI(title="Bhutanese food model service", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/health")
def health() -> dict[str, object]:
    served = current()
    return {"status": "ok", "model": served.name, "classes": served.classes, "input_size": list(served.input_size)}


def _side(request: Request, header: str) -> int:
    try:
        value = int(request.headers.get(header, ""))
    except ValueError:
        raise HTTPException(422, f"{header} must be an integer.") from None
    if not MIN_SIDE <= value <= MAX_SIDE:
        raise HTTPException(422, f"{header} must be between {MIN_SIDE} and {MAX_SIDE}.")
    return value


@app.post("/predict")
async def predict(request: Request) -> dict[str, object]:
    width, height = _side(request, "X-Width"), _side(request, "X-Height")
    expected = width * height * 3
    # Check the declared length before reading anything, so an oversized body is never buffered.
    if request.headers.get("content-length") != str(expected):
        raise HTTPException(422, f"Body must be exactly {expected} bytes of RGB pixels.")
    body = await request.body()
    if len(body) != expected:
        raise HTTPException(422, f"Body must be exactly {expected} bytes of RGB pixels.")
    pixels = np.frombuffer(body, np.uint8).reshape(height, width, 3)
    served = current()
    # Off the event loop: inference holds the lock.
    probabilities = await run_in_threadpool(_run, served, pixels)
    return {"model": served.name, "classes": served.classes, "probabilities": [float(p) for p in probabilities]}
