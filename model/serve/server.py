"""Model service: runs the trained Keras model and returns class probabilities.

The backend cannot import TensorFlow (its Python is too new for TensorFlow, and on Windows Smart App
Control blocks TensorFlow's DLLs), so the model runs here, in its own container, and the backend
calls it over HTTP on 127.0.0.1.

This service never parses image files. The backend has already validated and decoded the upload, and
sends raw RGB pixels (already shrunk to at most MAX_SIDE on the longest side, exactly as notebook 1
shrank the training photos). Here they are resized to the model's input size with the same bilinear
resize the training pipeline used, then classified.

    GET  /health   -> {"status", "model", "classes", "input_size"}
    POST /predict  body: width * height * 3 bytes (RGB, row-major); headers X-Width, X-Height
                   -> {"model", "classes", "probabilities"}
"""

import json
import os
import threading
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/models"))
MAX_SIDE = 512  # the backend never sends a longer side than this (notebook 1's MAX_SIDE)
MIN_SIDE = 16


def load() -> tuple[keras.Model, str, list[str], tuple[int, int]]:
    # model_info.json (written by notebook 2) names the deployed model and its class order.
    info = json.loads((MODEL_DIR / "model_info.json").read_text(encoding="utf-8"))
    name = Path(info["best_model"]).name  # a bare file name: never follow a path out of MODEL_DIR
    model = keras.models.load_model(MODEL_DIR / name, compile=False)  # safe_mode stays on
    classes = [str(c) for c in info["class_names"]]
    size = (int(info["input_size"][0]), int(info["input_size"][1]))
    if model.output_shape[-1] != len(classes):
        raise RuntimeError(f"{name} has {model.output_shape[-1]} outputs but {len(classes)} class names")
    return model, name, classes, size


MODEL, MODEL_NAME, CLASSES, INPUT_SIZE = load()
LOCK = threading.Lock()  # one prediction at a time keeps memory use flat


def classify(pixels: np.ndarray) -> np.ndarray:
    # Same resize as training (tf.image.resize, bilinear, no antialias), float32 in [0, 255].
    x = tf.image.resize(pixels[None].astype("float32"), INPUT_SIZE, method="bilinear")
    with LOCK:
        return MODEL(x, training=False).numpy()[0]


classify(np.zeros((INPUT_SIZE[0], INPUT_SIZE[1], 3), np.uint8))  # warm-up: the first call builds the graph

app = FastAPI(title="Bhutanese food model service", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "model": MODEL_NAME, "classes": CLASSES, "input_size": list(INPUT_SIZE)}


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
    probabilities = classify(pixels)
    return {"model": MODEL_NAME, "classes": CLASSES, "probabilities": [float(p) for p in probabilities]}
