
import cv2
import numpy as np
import pyopencl as cl

from clahe import MyCLAHE
from opencl_backend import OpenCLCLAHE

# Parametry testu
IMAGE = "data/BG_0005.tif"
TILE_GRID = (8, 8)
CLIP_LIMIT = 2.0

img = cv2.imread(IMAGE, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(IMAGE)

# Przygotowanie OpenCL i kompilacja kernela
gpu = OpenCLCLAHE(
    clip_limit=CLIP_LIMIT,
    tile_grid_size=TILE_GRID,
    variant="baseline",
    device_type="gpu"
)

tx, ty = TILE_GRID

# Identyczny padding jak w backendzie
padded, tw, th = gpu._pad_image(img, tx, ty)
height, width = padded.shape

# ------------------------------------------
# 1. Obliczenie LUT na GPU
# ------------------------------------------

mf = cl.mem_flags

d_img = cl.Buffer(
    gpu.context,
    mf.READ_ONLY | mf.COPY_HOST_PTR,
    hostbuf=padded
)

d_luts = cl.Buffer(
    gpu.context,
    mf.WRITE_ONLY,
    size=tx * ty * 256 * 4
)

gpu._hist_kernel(
    gpu.queue,
    (tx * gpu.hist_local_size, ty),
    (gpu.hist_local_size, 1),
    d_img,
    d_luts,
    np.int32(width),
    np.int32(height),
    np.int32(tw),
    np.int32(th),
    np.int32(tx),
    np.int32(ty),
    np.float32(CLIP_LIMIT)
)

luts_gpu = np.empty((ty, tx, 256), dtype=np.float32)
cl.enqueue_copy(gpu.queue, luts_gpu, d_luts, is_blocking=True)

# ------------------------------------------
# 2. Obliczenie LUT na CPU
# ------------------------------------------

cpu = MyCLAHE(clip_limit=CLIP_LIMIT)
luts_cpu = np.empty_like(luts_gpu)

for y in range(ty):
    for x in range(tx):
        tile = padded[
            y * th:(y + 1) * th,
            x * tw:(x + 1) * tw
        ]
        luts_cpu[y, x] = cpu._lut(tile)

# ------------------------------------------
# 3. Porownanie wynikow
# ------------------------------------------

diff = np.abs(luts_cpu - luts_gpu)

print("Liczba LUT:", tx * ty)
print("Liczba wartosci:", diff.size)
print("Roznych wartosci:", np.count_nonzero(diff))
print("Maksymalny blad:", diff.max())
print("Sredni blad:", diff.mean())

if np.array_equal(luts_cpu, luts_gpu):
    print("TEST OK - LUT CPU i GPU sa identyczne")
else:
    print("TEST FAILED - wykryto roznice")

    locations = np.argwhere(diff != 0)

    for y, x, i in locations[:10]:
        print(
            f"Kafelek ({x}, {y}), jasnosc {i}: "
            f"CPU={luts_cpu[y, x, i]}, "
            f"GPU={luts_gpu[y, x, i]}"
        )
