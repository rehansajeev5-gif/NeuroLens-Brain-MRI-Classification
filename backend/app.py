from pathlib import Path
import base64
import io
import os

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 16_000_000
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
origins = set(os.getenv("FRONTEND_ORIGINS", "https://neurolens-mri-4y6h.onrender.com").split(","))
origins.update(["http://localhost:8000", "http://127.0.0.1:8000"])
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.enable_cpu_mem_arena = False
session = ort.InferenceSession(
    str(Path(__file__).with_name("model.onnx")), options, providers=["CPUExecutionProvider"]
)


@app.after_request
def response_headers(response):
    origin = request.headers.get("Origin")
    response.vary.add("Origin")
    if origin in origins:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
@app.get("/health")
def health():
    return jsonify(status="online", model="resnet18")


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="Total upload must be under 12 MB."), 413


def infer(image):
    pixels = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
    pixels /= 255
    pixels -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    pixels /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = pixels.transpose(2, 0, 1)[None]
    logits, features, weights = session.run(None, {"input": tensor})
    probabilities = np.exp(logits[0] - logits.max())
    probabilities /= probabilities.sum()
    winner = int(probabilities.argmax())

    # For global average pooling followed by a linear classifier, Grad-CAM
    # weights equal the classifier weights divided by the spatial area.
    activation = weights[winner] @ features[0].reshape(512, -1)
    cam = Image.fromarray(np.maximum(activation, 0).reshape(7, 7))
    cam = np.asarray(cam.resize((224, 224), Image.Resampling.BILINEAR))
    span = np.ptp(cam)
    normalized = (cam - cam.min()) / span if span > 1e-8 else np.zeros_like(cam)
    heatmap = Image.fromarray((normalized * 255).astype(np.uint8))
    return winner, probabilities, heatmap



def image_to_data_url(image):
    """Convert an image into a format the browser can display."""

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=90
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"



def create_overlay(original_image, heatmap_image):
    """Blend the activation map with the original MRI."""

    original = original_image.resize(
        (224, 224)
    ).convert("RGB")

    heatmap_image = heatmap_image.resize(
        (224, 224)
    ).convert("L")

    heatmap_array = np.asarray(
        heatmap_image,
        dtype=np.float32
    )

    normalized = heatmap_array / 255.0

    # Build a red/yellow activation visualization.
    colored = np.zeros(
        (224, 224, 3),
        dtype=np.uint8
    )

    colored[:, :, 0] = np.clip(
        normalized * 255 * 2,
        0,
        255
    ).astype(np.uint8)

    colored[:, :, 1] = np.clip(
        (normalized - 0.35) * 255 * 1.8,
        0,
        255
    ).astype(np.uint8)

    colored[:, :, 2] = 0

    colored_heatmap = Image.fromarray(colored)

    return Image.blend(
        original,
        colored_heatmap,
        alpha=0.40
    )




def get_tumor_status(predicted_class):
    """
    Translate the model's predicted class into a UI status.

    These labels describe model output, not a medical diagnosis.
    """

    if predicted_class == "notumor":
        return {
            "tumor_status": "no_tumor_class_predicted",
            "status_label": "No-Tumor Class Predicted",
            "status_type": "no_tumor"
        }

    return {
        "tumor_status": "tumor_class_predicted",
        "status_label": "Tumor-Class Prediction",
        "status_type": "tumor_predicted"
    }


@app.post("/predict")
def predict():
    uploads = [file for file in request.files.getlist("images") if file.filename]
    if not uploads or len(uploads) > 10:
        return jsonify(error="Choose between 1 and 10 images."), 400

    results = []
    for upload in uploads:
        item = {"filename": upload.filename}
        try:
            with Image.open(upload.stream, formats=["JPEG", "PNG", "WEBP"]) as source:
                if source.width * source.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("Image too large")
                image = source.convert("RGB")
            winner, probabilities, heatmap = infer(image)
            label = CLASSES[winner]
            overlay = create_overlay(image, heatmap)
            image.thumbnail((512, 512))
            item.update(
                prediction=label,
                confidence=round(float(probabilities[winner]) * 100, 2),
                scores={name: round(float(score) * 100, 2)
                        for name, score in zip(CLASSES, probabilities)},
                original_image=image_to_data_url(image),
                heatmap_image=image_to_data_url(overlay),
                **get_tumor_status(label),
            )
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
            item["error"] = "Choose a valid JPEG, PNG or WebP image up to 16 megapixels."
        results.append(item)
    return jsonify(results=results, disclaimer="Educational prediction only. This is not a diagnosis.")


if __name__ == "__main__":
    app.run(port=5000)
