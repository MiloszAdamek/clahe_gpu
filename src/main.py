import cv2
import matplotlib.pyplot as plt
from clahe import MyCLAHE

img = cv2.imread("data/BG_0005.tif", cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image not found.")

configs = [
    (1.0, (4, 4)),
    (2.0, (4, 4)),
    (4.0, (4, 4)),
    (8.0, (4, 4)),
    (2.0, (8, 8)),
    (2.0, (16, 16)),
    (4.0, (8, 8)),
    (4.0, (16, 16)),
]

fig, axes = plt.subplots(3, 3, figsize=(15, 12))

axes[0, 0].imshow(img, cmap="gray")
axes[0, 0].set_title("Original")
axes[0, 0].axis("off")

for i, (clip_limit, tile_grid) in enumerate(configs):
    
    # my_clahe = MyCLAHE(clip_limit=clip_limit, tile_grid_size=tile_grid)
    # my_result = my_clahe.apply(img)

    opencv_clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    opencv_result = opencv_clahe.apply(img)

    ax = axes[(i + 1) // 3, (i + 1) % 3]
    ax.imshow(opencv_result, cmap="gray")
    ax.set_title(
        f"clipLimit={clip_limit}, tileGrid={tile_grid}"
    )
    ax.axis("off")

plt.tight_layout()
plt.show()
