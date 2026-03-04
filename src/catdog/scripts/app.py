import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

from catdog.constants import * 

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH)

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return redirect(url_for("index"))

    file = request.files["image"]

    if file.filename == "":
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    label, dog_conf, cat_conf = predict_image(filepath)

    return render_template(
        "result.html",
        filename=filename,
        label=label,
        dog_conf=dog_conf,
        cat_conf=cat_conf
    )

def main():
    app.run(host='0.0.0.0', port=5050, debug=True)

if __name__ == "__main__":
    main()