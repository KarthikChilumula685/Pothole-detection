from flask import Flask, request, render_template
import tensorflow as tf
import cv2
import numpy as np
import os

app = Flask(
    __name__,
    template_folder="../templates"
)


# -----------------------------
# Load trained model ONCE
# -----------------------------
model = tf.keras.models.load_model("models/road_damage_model.h5")

# -----------------------------
# Image preprocessing function
# -----------------------------
def preprocess_image(file):
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    return img

# -----------------------------
# Home page
# -----------------------------
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# -----------------------------
# Prediction route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return render_template("index.html", error="No image uploaded")

    file = request.files["image"]
    img = preprocess_image(file)

    if img is None:
        return render_template("index.html", error="Invalid image")

    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        label = "POTHOLE"
        confidence = prediction
    else:
        label = "NORMAL ROAD"
        confidence = 1 - prediction

    return render_template(
        "index.html",
        prediction=label,
        confidence=round(confidence * 100, 2)
    )

# -----------------------------
# Run server
# -----------------------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)

