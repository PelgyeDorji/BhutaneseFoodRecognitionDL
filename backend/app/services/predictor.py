"""The prediction seam: the rest of the app only calls `get_predictor().predict()`.

With MODEL_URL set, `ModelServicePredictor` asks the model service (model/serve, run by
docker compose) to classify each photo. The model runs in its own container because TensorFlow does
not support this backend's Python version, and on Windows Smart App Control blocks its DLLs.

Without MODEL_URL, `PlaceholderPredictor` answers. It is deterministic (the same photo always gets
the same answer) so the UI can be demoed, and every result it gives is labelled `placeholder-v0`.
"""

import hashlib
import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import httpx
from PIL import Image

from app.core.config import get_settings
from app.services.dishes import DISH_SLUGS, DISHES

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Guess:
    slug: str
    confidence: float


@dataclass(frozen=True)
class Result:
    model: str  # stored as Prediction.model_used
    guesses: list[Guess]  # best first


class PredictorUnavailable(RuntimeError):
    """The model could not be reached or answered with something unusable."""


class Predictor(Protocol):
    is_placeholder: bool

    @property
    def name(self) -> str | None: ...

    def predict(self, image: Image.Image, top_k: int = 3) -> Result: ...


class PlaceholderPredictor:
    name = "placeholder-v0"
    is_placeholder = True

    def predict(self, image: Image.Image, top_k: int = 3) -> Result:
        digest = hashlib.sha256(image.resize((32, 32)).tobytes()).digest()
        # Sharp enough that some answers clear the confidence threshold and some do not.
        logits = [digest[i % len(digest)] / 255 * 11 for i in range(len(DISHES))]
        peak = max(logits)
        exps = [math.exp(x - peak) for x in logits]
        total = sum(exps)
        ranked = sorted(
            (Guess(dish["slug"], e / total) for dish, e in zip(DISHES, exps, strict=True)),
            key=lambda guess: guess.confidence,
            reverse=True,
        )
        return Result(self.name, ranked[:top_k])


# Training photos were shrunk to at most 512 px (LANCZOS) before the model resized them to its input
# size, so the photo sent to the model service is shrunk the same way first.
MODEL_MAX_SIDE = 512


class ModelServicePredictor:
    is_placeholder = False

    def __init__(self, url: str, timeout: float) -> None:
        self._client = httpx.Client(base_url=url, timeout=httpx.Timeout(timeout, connect=2.0))

    @property
    def name(self) -> str | None:
        """The served model's file name, or None while the service can't be reached.

        Asked live each time (only /api/health uses it), so health reflects an outage at once.
        """
        try:
            response = self._client.get("/health", timeout=2.0)
            response.raise_for_status()
            return str(response.json()["model"])[:64]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

    def predict(self, image: Image.Image, top_k: int = 3) -> Result:
        small = image.convert("RGB")
        small.thumbnail((MODEL_MAX_SIDE, MODEL_MAX_SIDE), Image.Resampling.LANCZOS)
        width, height = small.size
        try:
            response = self._client.post(
                "/predict",
                content=small.tobytes(),
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Width": str(width),
                    "X-Height": str(height),
                },
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("model service request failed: %s", exc)
            raise PredictorUnavailable("The model service did not answer.") from exc
        return Result(*self._parse(data, top_k))

    @staticmethod
    def _parse(data: object, top_k: int) -> tuple[str, list[Guess]]:
        # Trust nothing in the reply: known dish slugs only, finite probabilities in [0, 1].
        # (Explicit checks, not assert: asserts vanish under python -O.)
        def unusable(why: str) -> PredictorUnavailable:
            log.error("model service sent an unusable reply: %s", why)
            return PredictorUnavailable("The model service sent an unusable reply.")

        if not isinstance(data, dict):
            raise unusable("not an object")
        model, classes, probabilities = data.get("model"), data.get("classes"), data.get("probabilities")
        if not isinstance(model, str) or not isinstance(classes, list) or not isinstance(probabilities, list):
            raise unusable("missing fields")
        if not classes or len(classes) != len(probabilities):
            raise unusable("class and probability counts differ")
        guesses = []
        for slug, p in zip(classes, probabilities, strict=True):
            if not isinstance(slug, str) or slug not in DISH_SLUGS:
                raise unusable("unknown class")
            if isinstance(p, bool) or not isinstance(p, int | float) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
                raise unusable("bad probability")
            guesses.append(Guess(slug, float(p)))
        guesses.sort(key=lambda guess: guess.confidence, reverse=True)
        return model[:64], guesses[:top_k]


@lru_cache
def get_predictor() -> Predictor:
    settings = get_settings()
    if settings.model_url:
        return ModelServicePredictor(settings.model_url, settings.model_timeout_seconds)
    return PlaceholderPredictor()
