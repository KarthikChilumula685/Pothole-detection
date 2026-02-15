import cv2
import matplotlib.pyplot as plt

# Read image
img = cv2.imread("data/road.jpg")

print(img[0][0])


# Check if image loaded
print("Image shape:", img.shape)

# OpenCV loads in BGR, convert to RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Show image
plt.imshow(img_rgb)
plt.title("Road Image")
plt.axis("off")
plt.show()
