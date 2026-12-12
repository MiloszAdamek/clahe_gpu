from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from clahe import MyCLAHE
from opencl_backend import OpenCLCLAHE, list_devices


def print_devices() -> None:
    devices = list_devices()
    if not devices:
        print("Brak dostepnych urzadzen OpenCL.")
        return
    print("Dostepne urzadzenia OpenCL:")
    for d in devices:
        local_kb = d.local_mem_bytes // 1024
        global_mb = d.global_mem_bytes // (1024 * 1024)
        print(
            f"  [platform={d.platform_idx}, device={d.device_idx}] "
            f"{d.device_type:4s} | {d.device_name} ({d.platform_name}) | "
            f"CU={d.compute_units}, maxWG={d.max_work_group_size}, "
            f"local={local_kb} KB, global={global_mb} MB"
        )


def compare_images(ref: np.ndarray, test: np.ndarray) -> dict[str, float]:
    diff = np.abs(ref.astype(np.int16) - test.astype(np.int16))
    return {
        "max_abs_diff": float(diff.max()),
        "mae": float(diff.mean()),
        "diff_pixels_pct": float((diff > 0).mean() * 100.0),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Uruchomienie CLAHE w OpenCL.")
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Wypisz dostepne platformy i urzadzenia OpenCL i zakoncz.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("data/BG_0005.tif"),
        help="Sciezka do obrazu wejsciowego.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Opcjonalna sciezka zapisu obrazu wynikowego.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "gpu", "cpu", "all"),
        default="auto",
        help="Typ urzadzenia OpenCL (domyslnie: auto -> GPU, fallback CPU).",
    )
    parser.add_argument("--platform", type=int, default=None, help="Indeks platformy OpenCL.")
    parser.add_argument("--device-idx", type=int, default=None, help="Indeks urzadzenia OpenCL.")
    parser.add_argument(
        "--device-name",
        type=str,
        default=None,
        help="Filtr po fragmencie nazwy urzadzenia/platformy (np. 'radeon', 'nvidia', 'pocl').",
    )
    parser.add_argument(
        "--variant",
        choices=("baseline", "r_per_block"),
        default="baseline",
        help="Wariant Jadra 1.",
    )
    parser.add_argument(
        "--r",
        type=int,
        default=8,
        help="Wspolczynnik replikacji R dla wariantu r_per_block.",
    )
    parser.add_argument("--clip-limit", type=float, default=2.0, help="Parametr clipLimit.")
    parser.add_argument(
        "--tile-grid",
        type=int,
        nargs=2,
        default=(8, 8),
        metavar=("TX", "TY"),
        help="Rozmiar siatki kafelkow (TX TY).",
    )
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="Porownaj wynik piksel po pikselu z referencja CPU (MyCLAHE).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        print_devices()
        return

    img = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    #cv2.imwrite("oryginal_grayscale.png", img)
    if img is None:
        raise FileNotFoundError(f"Nie mozna wczytac obrazu: {args.image}")

    clahe_cl = OpenCLCLAHE(
        clip_limit=args.clip_limit,
        tile_grid_size=tuple(args.tile_grid),
        variant=args.variant,
        replication_r=args.r,
        device_type=args.device,
        platform_idx=args.platform,
        device_idx=args.device_idx,
        name_filter=args.device_name,
    )

    print(
        f"Urzadzenie: {clahe_cl.device.name.strip()} "
        f"| Obraz: {img.shape[1]}x{img.shape[0]} "
        f"| Wariant: {args.variant}"
        + (f" (R={args.r})" if args.variant == "r_per_block" else "")
    )

    out_cl, timings = clahe_cl.apply(img, return_timings=True)
    print(
        "Czasy [ms]: "
        f"H2D={timings['h2d_ms']:.2f}, "
        f"K1={timings['kernel1_ms']:.2f}, "
        f"K2={timings['kernel2_ms']:.2f}, "
        f"D2H={timings['d2h_ms']:.2f}, "
        f"GPU_total={timings['total_gpu_ms']:.2f}, "
        f"Wall={timings['wall_ms']:.2f}"
    )

    if args.compare_cpu:
        t0 = time.perf_counter()
        cpu_ref = MyCLAHE(
            clip_limit=args.clip_limit,
            tile_grid_size=tuple(args.tile_grid),
        ).apply(img)
        cpu_ms = (time.perf_counter() - t0) * 1e3
        stats = compare_images(cpu_ref, out_cl)
        print(
            f"Porownanie z CPU (MyCLAHE: {cpu_ms:.2f} ms): "
            f"max_abs_diff={stats['max_abs_diff']:.0f}, "
            f"MAE={stats['mae']:.4f}, "
            f"diff_pixels={stats['diff_pixels_pct']:.2f}%"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), out_cl)
        print(f"Zapisano wynik: {args.output}")


if __name__ == "__main__":
    main()
