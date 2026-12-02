"""The backend's side of the model service: what it sends, and how it treats the replies."""

import io
import json

import httpx
import pytest
from PIL import Image

from app.api.routes import predictions
from app.services.dishes import DISHES
from app.services.predictor import ModelServicePredictor, PredictorUnavailable
from tests.conftest import jpeg

SLUGS = [dish["slug"] for dish in DISHES]


def service(handler) -> ModelServicePredictor:
    predictor = ModelServicePredictor("http://model.test", timeout=5)
    predictor._client = httpx.Client(base_url="http://model.test", transport=httpx.MockTransport(handler))
    return predictor


def reply(probabilities: list[float], model: str = "final_model.keras", classes=SLUGS) -> httpx.Response:
    # json.dumps, not json=: a reply carrying NaN must still be sendable (it writes the NaN token).
    body = json.dumps({"model": model, "classes": classes, "probabilities": probabilities})
    return httpx.Response(200, content=body, headers={"Content-Type": "application/json"})


def one_hot(slug: str, p: float = 0.9) -> list[float]:
    rest = (1 - p) / (len(SLUGS) - 1)
    return [p if s == slug else rest for s in SLUGS]


@pytest.fixture
def use(monkeypatch):
    def install(predictor) -> None:
        monkeypatch.setattr(predictions, "get_predictor", lambda: predictor)
    return install


def test_scan_uses_the_model_service(user_client, use):
    use(service(lambda request: reply(one_hot("ema_datshi"))))
    response = user_client.post("/api/predict", files={"file": ("dish.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["predicted_food"] == "ema_datshi"
    assert result["predicted_name"] == "Ema Datshi"
    assert result["model_used"] == "final_model.keras"
    assert result["is_placeholder"] is False
    assert result["is_confident"] is True
    assert result["confidence"] == pytest.approx(0.9)
    assert [g["slug"] for g in result["top"]][0] == "ema_datshi"
    assert len(result["top"]) == 3
    assert user_client.get("/api/history").json()["items"][0]["model_used"] == "final_model.keras"


def test_photo_is_sent_as_rgb_pixels_shrunk_like_the_training_photos():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["width"], seen["height"] = int(request.headers["X-Width"]), int(request.headers["X-Height"])
        seen["bytes"] = len(request.content)
        seen["type"] = request.headers["Content-Type"]
        return reply(one_hot("momo"))

    image = Image.open(io.BytesIO(jpeg(size=(2000, 1000)))).convert("RGB")
    result = service(handler).predict(image)
    assert (seen["width"], seen["height"]) == (512, 256)  # longest side 512, aspect kept
    assert seen["bytes"] == 512 * 256 * 3
    assert seen["type"] == "application/octet-stream"
    assert result.guesses[0].slug == "momo"
    assert image.size == (2000, 1000)  # the caller's image is not modified


def test_small_photos_are_not_enlarged():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["size"] = int(request.headers["X-Width"]), int(request.headers["X-Height"])
        return reply(one_hot("puta"))

    service(handler).predict(Image.new("RGB", (300, 200)))
    assert seen["size"] == (300, 200)


def test_model_service_down_fails_closed(user_client, use):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    use(service(handler))
    response = user_client.post("/api/predict", files={"file": ("dish.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 503
    assert "model" in response.json()["detail"]
    assert user_client.get("/api/history").json()["total"] == 0  # nothing stored


@pytest.mark.parametrize(
    "bad",
    [
        httpx.Response(500, json={"detail": "boom"}),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json=["not", "an", "object"]),
        reply(one_hot("momo"), classes=[*SLUGS[:-1], "pizza"]),  # a class the app doesn't know
        reply([0.5] * (len(SLUGS) - 1)),  # counts differ
        reply([float("nan")] * len(SLUGS)),
        reply([1.5] + [0.0] * (len(SLUGS) - 1)),  # not a probability
        reply([True] * len(SLUGS)),
        httpx.Response(200, json={"classes": SLUGS, "probabilities": one_hot("momo")}),  # no model name
    ],
)
def test_unusable_replies_are_rejected(bad):
    with pytest.raises(PredictorUnavailable):
        service(lambda request: bad).predict(Image.new("RGB", (64, 64)))


def test_model_name_is_capped_to_the_column_size():
    result = service(lambda request: reply(one_hot("goep"), model="m" * 500)).predict(Image.new("RGB", (64, 64)))
    assert result.model == "m" * 64


def test_health_reports_the_served_model(client, monkeypatch):
    from app import main

    health = {"status": "ok", "model": "final_model.keras", "classes": SLUGS, "input_size": [256, 256]}
    predictor = service(lambda request: httpx.Response(200, content=json.dumps(health)))
    monkeypatch.setattr(main, "get_predictor", lambda: predictor)
    assert client.get("/api/health").json() == {"status": "ok", "model": "final_model.keras", "placeholder": False}


def test_health_shows_no_model_while_the_service_is_down(client, monkeypatch):
    from app import main

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(main, "get_predictor", lambda: service(handler))
    assert client.get("/api/health").json()["model"] is None


def test_health_notices_when_the_service_goes_down():
    up = {"value": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if not up["value"]:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json={"status": "ok", "model": "final_model.keras"})

    predictor = service(handler)
    assert predictor.name == "final_model.keras"
    up["value"] = False
    assert predictor.name is None
