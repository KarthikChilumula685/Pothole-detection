import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# 1. Load trained model
# -----------------------------
model = tf.keras.models.load_model("models/road_damage_model.h5")

# -----------------------------
# 2. Load and preprocess image
# -----------------------------
image_path = "data/sample2.jpg"   # <-- put your test image here

img = cv2.imread(image_path)

if img is None:
    raise ValueError("❌ Image not found. Check the path!")

# Convert BGR to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Resize image
img = cv2.resize(img, (224, 224))

# Normalize
img = img / 255.0

# Add batch dimension
img = np.expand_dims(img, axis=0)

# -----------------------------
# 3. Make prediction
# -----------------------------
prediction = model.predict(img)[0][0]

# -----------------------------
# 4. Interpret result
# -----------------------------
if prediction > 0.5:
    label = "POTHOLE"
    confidence = prediction
else:
    label = "NORMAL ROAD"
    confidence = 1 - prediction

print(f"Prediction: {label}")
print(f"Confidence: {confidence * 100:.2f}%")

# -----------------------------
# 5. Display image with result
# -----------------------------
plt.imshow(img[0])
plt.title(f"{label} ({confidence * 100:.2f}%)")
plt.axis("off")
plt.show()
