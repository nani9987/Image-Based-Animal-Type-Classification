from __future__ import annotations

from io import BytesIO

from PIL import Image

from app import create_app


def image_payload():
    buffer = BytesIO()
    Image.new("RGB", (32, 32), "white").save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def fake_predictor(image):
    return {"prediction": "Goat", "confidence": 97.5, "heatmap": "ZmFrZQ=="}


def make_client():
    return create_app({"TESTING": True, "PREDICTOR": fake_predictor}).test_client()


def test_frontend_is_served():
    response = make_client().get("/")
    assert response.status_code == 200
    assert b"Goat vs Sheep AI Classifier" in response.data


def test_predict_returns_the_frontend_contract():
    response = make_client().post(
        "/predict",
        data={"image": (image_payload(), "animal.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.json["prediction"] == "Goat"
    assert response.json["confidence"] == 97.5


def test_predict_rejects_missing_and_invalid_files():
    client = make_client()
    assert client.post("/predict").status_code == 400
    response = client.post(
        "/predict",
        data={"image": (BytesIO(b"not an image"), "animal.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_missing_model_returns_a_configuration_response_instead_of_crashing():
    client = create_app({"TESTING": True}).test_client()
    response = client.post(
        "/predict",
        data={"image": (image_payload(), "animal.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    assert "Model is not configured" in response.json["error"]
