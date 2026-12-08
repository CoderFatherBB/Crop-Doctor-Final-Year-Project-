"""Crop Doctor's local Flask prototype."""

import base64
import binascii
from functools import lru_cache
from hmac import compare_digest
from io import BytesIO
import os
from pathlib import Path
import re
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from uuid import uuid4

from flask import Flask, abort, jsonify, redirect, render_template, request, session, url_for
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent
CROPS = {
    "sugarcane": ("sugarcane.keras", (
        "Banded Chlorosis", "Brown Rust", "Brown Spot", "Dried Leaves",
        "Grassy Shoot", "Healthy", "Pokkah Boeng", "Sett Rot", "Smut",
        "Viral Disease", "Yellow Leaf",
    )),
    "grapes": ("grapes_model.keras", ("Black Rot", "ESCA", "Healthy", "Leaf Blight")),
}
MAX_PIXELS = 12_000_000

app = Flask(__name__, static_folder=None)
app.config.update(
    SECRET_KEY=os.environ.get("CROP_DOCTOR_SECRET_KEY") or token_urlsafe(32),
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_HTTPONLY=True,
    MODEL_DIR=ROOT / "models",
    DATA_DIR=ROOT / "instance" / "datasets",
    ENABLE_INFERENCE=os.environ.get("CROP_DOCTOR_ENABLE_INFERENCE") == "1",
    ADMIN_PASSWORD=os.environ.get("CROP_DOCTOR_ADMIN_PASSWORD"),
)


@app.get("/assets/site.css")
def stylesheet():
    from flask import send_from_directory

    return send_from_directory(ROOT / "static" / "css", "styles.css")


@app.before_request
def require_same_origin_post():
    # Browser form submissions must carry the token from the current session.
    if request.method == "POST":
        expected = session.get("csrf", "")
        supplied = request.form.get("csrf", "") if not request.is_json else request.headers.get("X-CSRF-Token", "")
        if not expected or not compare_digest(expected.encode(), supplied.encode()):
            abort(400)


@app.context_processor
def csrf_context():
    if "csrf" not in session:
        session["csrf"] = token_urlsafe(32)
    return {"csrf": session["csrf"]}


def open_photo(upload):
    try:
        with Image.open(upload.stream) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Choose a JPEG, PNG, or WebP image.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image dimensions are too large. Try a smaller image.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, binascii.Error) as exc:
        raise ValueError("Could not read the image. Try a valid JPEG, PNG, or WebP file.") from exc


def image_preview(image):
    preview = image.copy()
    preview.thumbnail((640, 640))
    buffer = BytesIO()
    preview.save(buffer, "JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@lru_cache(maxsize=2)
def load_classifier(crop, model_dir):
    from keras.models import load_model

    return load_model(model_dir / CROPS[crop][0], safe_mode=True, compile=False)


def predict(image, crop):
    import numpy as np

    model = load_classifier(crop, Path(app.config["MODEL_DIR"]))
    _, height, width, channels = model.input_shape
    if not height or not width or channels != 3:
        raise ValueError("Unexpected model input shape")
    inputs = np.asarray(image.resize((width, height)), dtype="float32") / 255.0
    predictions = np.asarray(model.predict(inputs[None, ...], verbose=0))[0]
    labels = CROPS[crop][1]
    if predictions.shape != (len(labels),) or not np.isfinite(predictions).all():
        raise ValueError("Unexpected model output shape")
    if (predictions < 0).any() or not np.isclose(predictions.sum(), 1.0, atol=0.01):
        raise ValueError("Classifier did not return normalized scores")
    index = int(predictions.argmax())
    score = float(predictions[index])
    return ("Uncertain prediction" if score < .5 else labels[index]), score


@app.get("/")
@app.get("/user_dashboard")
def user_dashboard():
    return render_template("user_dashboard.html", enabled=app.config["ENABLE_INFERENCE"], crops=CROPS)


@app.post("/upload")
def upload_file():
    crop = request.form.get("crop")
    upload = request.files.get("file")
    context = {"enabled": app.config["ENABLE_INFERENCE"], "crops": CROPS, "crop": crop}
    if crop not in CROPS or not upload or not upload.filename:
        return render_template("user_dashboard.html", **context, error="Select a crop and an image."), 400
    try:
        image = open_photo(upload)
    except ValueError as exc:
        return render_template("user_dashboard.html", **context, error=str(exc)), 400

    preview = image_preview(image)
    if not app.config["ENABLE_INFERENCE"]:
        return render_template("user_dashboard.html", **context, preview=preview)
    try:
        label, score = predict(image, crop)
    except Exception:
        app.logger.exception("Crop model could not run")
        return render_template(
            "user_dashboard.html", **context, preview=preview,
            error="Could not run this model. Check the local model setup.",
        ), 503
    return render_template("user_dashboard.html", **context, preview=preview, label=label, score=score)


@app.get("/chatbot")
def chatbot_page():
    return render_template("chatbot.html")


@app.post("/chat")
def chat():
    return jsonify(error="AgriBot is unavailable: the public repository has tokenizer files but no model weights."), 503


@app.route("/admin_dashboard", methods=["GET", "POST"])
def admin_dashboard():
    password = app.config["ADMIN_PASSWORD"]
    if not password:
        abort(404)
    if request.method == "POST":
        supplied = request.form.get("password", "").encode()
        if not compare_digest(supplied, password.encode()):
            return render_template("admin_dashboard.html", error="Incorrect local admin password."), 403
        session.clear()
        session["admin"] = True
        return redirect(url_for("train_model"))
    return render_template("admin_dashboard.html")


@app.route("/train_model", methods=["GET", "POST"])
def train_model():
    if not app.config["ADMIN_PASSWORD"] or not session.get("admin"):
        abort(403)
    if request.method == "GET":
        return render_template("train_model.html")
    crop = request.form.get("crop_name", "").strip()
    label = request.form.get("class_name", "").strip()
    photos = [file for file in request.files.getlist("photos") if file.filename]
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", value) for value in (crop, label)):
        return render_template("train_model.html", error="Use letters, numbers, underscores or hyphens in the names."), 400
    if not 5 <= len(photos) <= 10:
        return render_template("train_model.html", error="Choose 5 to 10 images for one label."), 400

    data_dir = Path(app.config["DATA_DIR"])
    data_dir.mkdir(parents=True, exist_ok=True)
    batch_name = uuid4().hex
    try:
        with TemporaryDirectory(dir=data_dir) as temp:
            staged = Path(temp) / "batch"
            output = staged / crop / label
            output.mkdir(parents=True)
            for index, photo in enumerate(photos, start=1):
                image = open_photo(photo)
                image.save(output / f"{index:02d}.jpg", "JPEG", quality=90)
            staged.rename(data_dir / batch_name)
    except ValueError as exc:
        return render_template("train_model.html", error=str(exc)), 400
    return render_template("train_model.html", success=f"Saved {len(photos)} images locally. No model was trained.")


@app.errorhandler(413)
def too_large(_error):
    return render_template("user_dashboard.html", enabled=app.config["ENABLE_INFERENCE"],
                           crops=CROPS, error="Request exceeded the 16 MiB limit."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
