
import cv2
import matplotlib.pyplot as plt

from clahe import MyCLAHE
from clahe_sliding import SlidingWindowCLAHE


# ==========================================
# 1. WCZYTANIE OBRAZU
# ==========================================

img = cv2.imread("data/BG_0005.tif", cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image not found.")

print(f"Image size: {img.shape[1]} x {img.shape[0]}")


# ==========================================
# 2. PARAMETRY
# ==========================================

CLIP_LIMIT = 2.0
TILE_GRID_SIZE = (8, 8)
WINDOW_SIZE = (33, 33)


# ==========================================
# 3. CLAHE - KAFELKI
# ==========================================

clahe_tiles = MyCLAHE(
    clip_limit=CLIP_LIMIT,
    tile_grid_size=TILE_GRID_SIZE
)

result_tiles = clahe_tiles.apply(img)


# ==========================================
# 4. CLAHE - OKNO PRZESUWNE
# ==========================================

clahe_sliding = SlidingWindowCLAHE(
    clip_limit=CLIP_LIMIT,
    window_size=WINDOW_SIZE
)

result_sliding = clahe_sliding.apply(img)


# ==========================================
# 5. WYSWIETLANIE WYNIKOW
# ==========================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

images = [img, result_tiles, result_sliding]

titles = [
    "Original",
    f"CLAHE Tiles {TILE_GRID_SIZE}",
    f"CLAHE Sliding Window {WINDOW_SIZE}"
]

for ax, image, title in zip(axes, images, titles):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")


cv2.imwrite("result_tiles.tif", result_tiles)
cv2.imwrite("result_sliding.tif", result_sliding)

plt.tight_layout()
plt.show()


