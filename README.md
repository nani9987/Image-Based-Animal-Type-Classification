# Image-Based Animal Type Classification

A Flask application that classifies uploaded goat and sheep images and returns a Grad-CAM heatmap.

## Request flow

1. The browser selects an image and sends it as multipart form data to POST /predict.
2. Flask accepts only JPEG or PNG images up to 10 MB and 20 megapixels, verifies that Pillow can decode the image, converts it to RGB, and runs the local PyTorch model.
3. The response contains the predicted label, confidence, and a base64-encoded heatmap. The browser renders those values locally.

The frontend is served by the same Flask application, so the browser calls the relative /predict endpoint on the same origin.

## Authentication and credentials

The application deliberately has no accounts, login endpoint, sessions, API keys, bearer tokens, or third-party identity provider. POST /predict is a public inference endpoint. The model file is loaded locally and is not sent to any external service.

Keep goat_sheep_model.pth private and obtain it only from a trusted source. It is intentionally excluded from version control; PyTorch model artifacts can execute code when loaded if they are malicious.

## Run locally

1. Create and activate a Python environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Place the trusted `goat_sheep_model.pth` file in the repository root.
4. Run `python app.py` and open `http://localhost:7860`.

The server starts even when the model artifact is absent. In that state, the UI remains available and `/predict` returns a clear `503` configuration response rather than crashing. Run `pytest -q` and `node --check script.js` to verify the API and browser contract without a model artifact.

## Container

Build and run after placing the model artifact in the project directory:

    docker build -t goat-sheep-classifier .
    docker run --rm -p 7860:7860 goat-sheep-classifier
