import base64
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import service.app as service_app
from kb.routes import CANONICAL_ROUTES, Route
from service.app import app
from service.config import Settings
from vision.clip_model import VisionUnavailable

client = TestClient(app)


def _small_png() -> bytes:
    image = Image.new("RGB", (2, 2), (120, 120, 120))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_health_reports_loaded_source_records():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["knowledge_records"] >= 10


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("Where should a banana peel go?", "en"),
        ("Wohin mit einer Bananenschale?", "de"),
        ("Muz kabuğu nereye atılır?", "tr"),
    ],
)
def test_bonn_banana_peel_uses_official_biowaste_evidence(question, language):
    response = client.post(
        "/answer",
        json={"question": question, "city": "bonn", "language": language},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["route"] == Route.ORGANIC_WASTE
    assert body["language"] == language
    assert body["source_url"] == (
        "https://www.bonnorange.de/service/privatpersonen/abfaelle-tonnen-co/uebersicht"
    )
    assert body["evidence"][0]["city"] == "bonn"


def test_cors_allows_local_frontend_and_rejects_unconfigured_origin():
    allowed = client.options(
        "/answer",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"

    rejected = client.options(
        "/answer",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert rejected.status_code == 400
    assert "access-control-allow-origin" not in rejected.headers


def test_cors_rejects_wildcard_origins():
    with pytest.raises(ValueError, match="explicit HTTP\\(S\\) origins"):
        Settings(cors_origins="*")


def test_openapi_documents_json_and_multipart_answer_inputs():
    spec = client.get("/openapi.json").json()
    content = spec["paths"]["/answer"]["post"]["requestBody"]["content"]
    assert "application/json" in content
    assert "multipart/form-data" in content
    assert content["multipart/form-data"]["schema"]["properties"]["image"]["format"] == "binary"


def test_blank_optional_template_values_are_unset():
    settings = Settings(_env_file=".env.example")
    assert settings.qdrant_url is None
    assert settings.gemini_api_key is None
    assert settings.hf_home == Path("data") / "huggingface"


def test_retrieve_request_filters_by_city_and_returns_source():
    response = client.post(
        "/retrieve",
        json={"query": "paper cardboard", "city": "bonn", "limit": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["city"] == "bonn"
    assert body["results"][0]["record"]["city"] == "bonn"
    assert body["results"][0]["record"]["route"] == Route.PAPER_CARDBOARD
    assert body["results"][0]["record"]["source_url"].startswith("https://")


def test_answer_json_has_exactly_one_canonical_route():
    response = client.post(
        "/answer",
        json={
            "question": "Where does a banana peel go?",
            "city": "duesseldorf",
            "language": "en",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["route"] == Route.ORGANIC_WASTE
    assert body["route"] in CANONICAL_ROUTES
    assert body["source_url"] == "https://www.awista-kommunal.de/abfall-abc/obstrest"
    assert body["evidence"][0]["city"] == "duesseldorf"


def test_multipart_answer_is_supported():
    response = client.post(
        "/answer",
        data={"question": "battery", "city": "bonn", "language": "en"},
    )
    assert response.status_code == 200
    assert response.json()["route"] == Route.HAZARDOUS_WASTE


def test_invalid_image_is_rejected_before_model_loading():
    response = client.post(
        "/classify",
        files={"image": ("not-image.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_corrupt_multipart_image_is_rejected_by_answer_endpoint():
    response = client.post(
        "/answer",
        data={"city": "bonn", "language": "en"},
        files={"image": ("corrupt.png", b"not a real PNG", "image/png")},
    )
    assert response.status_code == 400


def test_valid_image_surfaces_missing_vision_dependency(monkeypatch):
    def unavailable(_data):
        raise VisionUnavailable("CLIP not installed")

    monkeypatch.setattr(service_app, "classify_image", unavailable)
    response = client.post(
        "/classify",
        files={"image": ("sample.png", _small_png(), "image/png")},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "CLIP not installed"


def test_json_image_input_surfaces_missing_vision_dependency(monkeypatch):
    def unavailable(_data):
        raise VisionUnavailable("CLIP not installed")

    monkeypatch.setattr(service_app, "classify_image", unavailable)
    image = base64.b64encode(_small_png()).decode("ascii")
    response = client.post(
        "/answer",
        json={"question": "What is this?", "city": "bonn", "image_base64": image},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "CLIP not installed"


def test_answer_requires_question_or_image():
    response = client.post("/answer", json={"city": "bonn"})
    assert response.status_code == 422


def test_invalid_base64_image_is_rejected():
    response = client.post(
        "/answer",
        json={"city": "bonn", "image_base64": "not-base64!"},
    )
    assert response.status_code == 422


def test_image_only_multipart_request_reaches_vision_and_answers(monkeypatch):
    monkeypatch.setattr(
        service_app,
        "classify_image",
        lambda _data: [{"label": "a household battery", "score": 0.8}],
    )
    response = client.post(
        "/answer",
        data={"city": "bonn", "language": "en"},
        files={"image": ("sample.png", _small_png(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["route"] == Route.HAZARDOUS_WASTE

