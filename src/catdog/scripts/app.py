import mimetypes
import os
import re
import time
import uuid
import numpy as np
import tensorflow as tf
from flask import Flask, Response, abort, render_template, request
from PIL import Image
from tensorflow.keras.preprocessing import image
from werkzeug.exceptions import RequestEntityTooLarge

from catdog.constants import *

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH)

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Extension each accepted Pillow format is stored under
FORMAT_EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "BMP": "bmp"}
# Stored uploads are always named <uuid hex>.<ext>; anything else is rejected
UPLOAD_NAME_RE = re.compile(r"[0-9a-f]{32}\.(?:jpg|png|bmp)")

ALLOWED_EXTENSIONS_TEXT = ", ".join(f".{ext}" for ext in ALLOWED_IMAGE_FORMATS)


# -----------------------
# Upload Helpers
# -----------------------
def detect_image_format(file) -> str | None:
    """Return the file's Pillow format if it is an image the model accepts, else None.

    Checks both the extension and the actual file contents, so a renamed
    non-image (or an unsupported format with a .jpg name) is rejected.
    """
    filename = file.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_IMAGE_FORMATS:
        return None

    try:
        with Image.open(file.stream) as img:
            fmt = img.format
            img.verify()
    except Exception:  # Pillow raises many different types for bad images
        return None
    finally:
        file.stream.seek(0)

    if fmt not in ALLOWED_IMAGE_FORMATS.values():
        return None
    return fmt


def purge_stale_uploads():
    """Delete uploads whose result page was never viewed."""
    cutoff = time.time() - UPLOAD_TTL_SECONDS
    for path in UPLOAD_FOLDER.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass  # Already removed by another request, or still in use


# -----------------------
# Prediction Function
# -----------------------
def predict_image(img_path: str):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    dog_confidence = float(prediction * 100)
    cat_confidence = float((1 - prediction) * 100)

    if prediction >= 0.5:
        label = "Dog"
    else:
        label = "Cat"

    return label, round(dog_confidence, 2), round(cat_confidence, 2)


# -----------------------
# Routes
# -----------------------
def render_upload_error(message: str, status: int = 400):
    return render_template(
        "index.html",
        error=message,
        allowed_extensions=ALLOWED_EXTENSIONS_TEXT,
    ), status


@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    return render_upload_error(f"That file is too large. The limit is {limit_mb} MB.", 413)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", allowed_extensions=ALLOWED_EXTENSIONS_TEXT)


@app.route("/predict", methods=["POST"])
def predict():
    purge_stale_uploads()

    file = request.files.get("image")
    if file is None or file.filename == "":
        return render_upload_error("Please choose an image to upload.")

    fmt = detect_image_format(file)
    if fmt is None:
        return render_upload_error(
            f"Unsupported file. Please upload a valid image of type: {ALLOWED_EXTENSIONS_TEXT}."
        )

    # Random name: avoids collisions between users and never trusts the client's filename
    filename = f"{uuid.uuid4().hex}.{FORMAT_EXTENSIONS[fmt]}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        label, dog_conf, cat_conf = predict_image(filepath)
    except Exception:
        os.remove(filepath)
        raise

    return render_template(
        "result.html",
        filename=filename,
        label=label,
        dog_conf=dog_conf,
        cat_conf=cat_conf
    )


@app.route("/uploads/<name>", methods=["GET"])
def uploaded_image(name: str):
    """Serve an uploaded image once, then delete it."""
    if not UPLOAD_NAME_RE.fullmatch(name):
        abort(404)

    path = UPLOAD_FOLDER / name
    try:
        data = path.read_bytes()
        path.unlink()
    except FileNotFoundError:
        abort(404)

    response = Response(data, mimetype=mimetypes.guess_type(name)[0])
    # The file no longer exists, so don't let the browser think it can reuse it
    response.headers["Cache-Control"] = "no-store"
    return response


def main():
    app.run(host='0.0.0.0', port=5050, debug=True)

if __name__ == "__main__":
    main()
