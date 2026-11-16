import cv2
import matplotlib.pyplot as plt

img = cv2.imread("data/BG_0005.tif", cv2.IMREAD_GRAYSCALE)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

result = clahe.apply(img)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(result, cmap="gray")
plt.title("CLAHE")
plt.axis("off")

plt.show()