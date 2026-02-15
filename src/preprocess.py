import cv2
import matplotlib.pyplot as plt

img = cv2.imread("data/road.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img = cv2.resize(img, (224, 224))
img = img / 255.0   # normalization

print("Final shape:", img.shape)
print("Pixel range:", img.min(), "to", img.max())

plt.imshow(img)
plt.title("Preprocessed Image")
plt.axis("off")
plt.show()
