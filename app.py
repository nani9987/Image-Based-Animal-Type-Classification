"""Same-origin Flask API for the goat and sheep image classifier."""

from __future__ import annotations

import base64
import os
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "goat_sheep_model.pth"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}
CLASSES = ["Goat", "Sheep"]


class ModelUnavailable(RuntimeError):
    """Raised when the local inference model cannot be loaded safely."""


_model = None
_model_error: str | None = None


def load_model():
    """Load the local model only when a valid prediction request arrives."""
    global _model, _model_error
    if _model is not None:
        return _model
    if _model_error is not None:
        raise ModelUnavailable(_model_error)
    if not MODEL_PATH.is_file():
        message = "Model is not configured. Add a trusted goat_sheep_model.pth file to the project root."
        _model_error = message
        raise ModelUnavailable(message)

    try:
        import torch

        model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        model.eval()
        _model = model
        return model
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
        message = f"Could not load the configured model: {error}"
        _model_error = message
        raise ModelUnavailable(message) from error


def decode_upload(upload) -> Image.Image:
    """Decode only safe JPEG/PNG input and retain it in memory."""
    if upload is None or not upload.filename:
        raise ValueError("Choose a JPEG or PNG image before submitting.")
    if not secure_filename(upload.filename):
        raise ValueError("Invalid file name.")

    payload = upload.read()
    if not payload:
        raise ValueError("The uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError("Image must be 10 MB or smaller.")

    try:
        with Image.open(BytesIO(payload)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions are too large.")
            if source.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Only JPEG and PNG images are supported.")
            source.verify()
        with Image.open(BytesIO(payload)) as source:
            return source.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise ValueError("The uploaded file is not a valid image.") from error


def classify(image: Image.Image) -> dict:
    """Run the local model and create a Grad-CAM overlay."""
    try:
        model = load_model()

        import torch
        import torch.nn.functional as functional
        import torchvision.transforms as transforms

        from gradcam import generate_gradcam

        transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = functional.softmax(outputs, dim=1)
            predicted = int(torch.argmax(probabilities, dim=1).item())
            confidence = float(torch.max(probabilities).item())

        if predicted >= len(CLASSES):
            raise ModelUnavailable("Model output does not match the supported class labels.")

        cam = generate_gradcam(model, image_tensor)
        cam = cv2.resize(cam, (224, 224))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        original = np.array(image.resize((224, 224)))
        overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
        encoded, buffer = cv2.imencode(".jpg", overlay)
        if not encoded:
            raise ModelUnavailable("Could not encode the Grad-CAM visualization.")

        return {
            "prediction": CLASSES[predicted],
            "confidence": round(confidence * 100, 2),
            "heatmap": base64.b64encode(buffer).decode("utf-8"),
        }
    except ModelUnavailable:
        raise
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
        raise ModelUnavailable(f"Prediction could not be completed: {error}") from error


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    if test_config:
        app.config.update(test_config)

    predictor = app.config.get("PREDICTOR", classify)

    @app.get("/")
    def index():
        return send_from_directory(BASE_DIR, "index.html")

    @app.get("/<path:path>")
    def static_files(path):
        return send_from_directory(BASE_DIR, path)

    @app.get("/api/health")
    def health():
        if MODEL_PATH.is_file() and _model_error is None:
            return jsonify({"status": "configured", "message": "Model file is configured."})
        return jsonify({"status": "model_not_configured", "message": "Add a trusted model file before inference."})

    @app.post("/predict")
    def predict():
        try:
            return jsonify(predictor(decode_upload(request.files.get("image"))))
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except ModelUnavailable as error:
            return jsonify({"error": str(error)}), 503

    @app.errorhandler(RequestEntityTooLarge)
    def handle_oversized_upload(error):
        return jsonify({"error": "Image must be 10 MB or smaller."}), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "7860")), debug=False)
