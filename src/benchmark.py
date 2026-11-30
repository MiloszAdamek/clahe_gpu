from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from opencl_backend import OpenCLCLAHE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CLAHE")
    parser.add_argument("--image", type=Path, default=Path("data/BG_0005.tif"))
    parser.add_argument("--device", choices=("auto", "gpu", "cpu", "all"), default="auto")
    parser.add_argument("--device-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    img = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Nie mozna wczytac obrazu: {args.image}")

    clahe_cl = OpenCLCLAHE(device_type=args.device, name_filter=args.device_name)
    print(f"Urzadzenie: {clahe_cl.device.name.strip()} | Obraz: {img.shape[1]}x{img.shape[0]}")

    # TODO: testy na wielu rozdzielczosciach i porownanie z CPU / OpenCV
    _, timings = clahe_cl.apply(img, return_timings=True)
    print(timings)


if __name__ == "__main__":
    main()
