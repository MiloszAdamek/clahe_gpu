"""Benchmark wydajnosci CLAHE: CPU (NumPy) vs OpenCV vs OpenCL (GPU/CPU).

Scenariusze:
  1. resolutions - skalowanie po rozdzielczosci obrazu (stala siatka kafelkow)
  2. tiles       - skalowanie po siatce kafelkow (stala rozdzielczosc)

Przyklady:
  python src/benchmark.py --device gpu
  python src/benchmark.py --device gpu --warmup 5 --runs 30 --cpu-runs 5
  python src/benchmark.py --device gpu --include-r-per-block --r-values 4 8 16
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np

from clahe import MyCLAHE
from opencl_backend import OpenCLCLAHE, select_device


DEFAULT_RESOLUTIONS = ["512x512", "1024x1024", "2048x2048", "3840x2160", "orig"]
DEFAULT_TILES = ["4x4", "8x8", "16x16", "32x32"]


@dataclass(kw_only=True)
class BenchmarkRow:
    scenario: str
    device: str
    impl: str
    r: int | None = None
    width: int
    height: int
    mpix: float
    tile_x: int
    tile_y: int
    clip_limit: float
    runs: int
    wall_med_ms: float
    wall_std_ms: float
    gpu_total_med_ms: float | None = None
    h2d_med_ms: float | None = None
    k1_med_ms: float | None = None
    k2_med_ms: float | None = None
    d2h_med_ms: float | None = None
    mpix_per_s_wall: float
    mpix_per_s_gpu: float | None = None
    speedup_vs_cpu: float | None = None
    speedup_vs_opencv: float | None = None
    max_abs_diff_cpu: int | None = None
    mae_cpu: float | None = None


def parse_pair(spec: str, orig_shape: tuple[int, int] | None = None) -> tuple[int, int]:
    """Parsuje 'AxB' na (A, B), a dla 'orig' zwraca (width, height) obrazu."""
    if orig_shape is not None and spec.lower() == "orig":
        return orig_shape[1], orig_shape[0]
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Niepoprawny format: {spec!r} (oczekiwano AxB).")
    return int(parts[0]), int(parts[1])


def resize_image(img: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape
    if (w, h) == (width, height):
        return np.ascontiguousarray(img, dtype=np.uint8)
    interp = cv2.INTER_AREA if (width < w and height < h) else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(img, (width, height), interpolation=interp), dtype=np.uint8)


def diff_metrics(ref: np.ndarray, test: np.ndarray) -> tuple[int, float]:
    diff = np.abs(ref.astype(np.int16) - test.astype(np.int16))
    return int(diff.max()), float(diff.mean())


def median_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.median(arr)), float(np.std(arr))


def measure_cpu(
    fn: Callable[[np.ndarray], np.ndarray],
    img: np.ndarray,
    warmup: int,
    runs: int,
) -> tuple[np.ndarray, list[float]]:
    out = img
    for _ in range(warmup):
        out = fn(img)
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn(img)
        times_ms.append((time.perf_counter() - t0) * 1e3)
    return out, times_ms


def measure_opencl(
    runner: OpenCLCLAHE,
    img: np.ndarray,
    warmup: int,
    runs: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    out = img
    for _ in range(warmup):
        out = runner.apply(img, return_timings=False)
    samples: list[dict[str, float]] = []
    for _ in range(runs):
        out, timings = runner.apply(img, return_timings=True)
        samples.append(timings)
    return out, samples


def benchmark_config(
    scenario: str,
    img: np.ndarray,
    tile_grid: tuple[int, int],
    device: object,
    device_label: str,
    args: argparse.Namespace,
) -> list[BenchmarkRow]:
    h, w = img.shape
    mpix = (w * h) / 1e6
    tx, ty = tile_grid
    rows: list[BenchmarkRow] = []

    def make_row(device_name: str, impl: str, runs: int, wall_med: float, wall_std: float, **extra) -> BenchmarkRow:
        return BenchmarkRow(
            scenario=scenario,
            device=device_name,
            impl=impl,
            width=w,
            height=h,
            mpix=mpix,
            tile_x=tx,
            tile_y=ty,
            clip_limit=args.clip_limit,
            runs=runs,
            wall_med_ms=wall_med,
            wall_std_ms=wall_std,
            mpix_per_s_wall=mpix / (wall_med * 1e-3),
            **extra,
        )

    # 1. CPU referencja (MyCLAHE - NumPy)
    cpu_ref: np.ndarray | None = None
    cpu_med_ms: float | None = None
    if not args.skip_cpu:
        my_clahe = MyCLAHE(clip_limit=args.clip_limit, tile_grid_size=tile_grid)
        cpu_ref, cpu_times = measure_cpu(my_clahe.apply, img, warmup=min(1, args.warmup), runs=args.cpu_runs)
        cpu_med_ms, cpu_std_ms = median_std(cpu_times)
        rows.append(
            make_row("CPU (NumPy)", "cpu_numpy", args.cpu_runs, cpu_med_ms, cpu_std_ms, max_abs_diff_cpu=0, mae_cpu=0.0)
        )

    # 2. OpenCV CPU (C++/SIMD)
    cv_clahe = cv2.createCLAHE(clipLimit=args.clip_limit, tileGridSize=tile_grid)
    cv_out, cv_times = measure_cpu(cv_clahe.apply, img, warmup=args.warmup, runs=args.runs)
    cv_med_ms, cv_std_ms = median_std(cv_times)
    cv_diff = diff_metrics(cpu_ref, cv_out) if cpu_ref is not None else (None, None)
    rows.append(
        make_row("CPU (OpenCV)", "opencv", args.runs, cv_med_ms, cv_std_ms, max_abs_diff_cpu=cv_diff[0], mae_cpu=cv_diff[1])
    )

    # 3. OpenCL warianty
    ocl_specs: list[tuple[str, str, int | None]] = [("ocl_baseline", "baseline", None)]
    if args.include_r_per_block:
        ocl_specs.extend((f"ocl_r_per_block_R{r}", "r_per_block", r) for r in args.r_values)

    ref_img = cpu_ref if cpu_ref is not None else cv_out
    for impl_name, variant, r_val in ocl_specs:
        try:
            runner = OpenCLCLAHE(
                clip_limit=args.clip_limit,
                tile_grid_size=tile_grid,
                variant=variant,
                replication_r=r_val or 8,
                device=device,
            )
        except ValueError as exc:
            print(f"[SKIP] {impl_name} ({w}x{h}, {tx}x{ty}): {exc}")
            continue

        ocl_out, samples = measure_opencl(runner, img, warmup=args.warmup, runs=args.runs)
        wall_med, wall_std = median_std([s["wall_ms"] for s in samples])
        med = lambda key: float(np.median([s[key] for s in samples]))
        gpu_med = med("total_gpu_ms")
        max_d, mae = diff_metrics(ref_img, ocl_out)

        rows.append(
            make_row(
                device_label,
                impl_name,
                args.runs,
                wall_med,
                wall_std,
                r=r_val,
                gpu_total_med_ms=gpu_med,
                h2d_med_ms=med("h2d_ms"),
                k1_med_ms=med("kernel1_ms"),
                k2_med_ms=med("kernel2_ms"),
                d2h_med_ms=med("d2h_ms"),
                mpix_per_s_gpu=mpix / (gpu_med * 1e-3) if gpu_med > 0 else None,
                max_abs_diff_cpu=max_d,
                mae_cpu=mae,
            )
        )

    # Jednolite wyliczenie przyspieszen dla wszystkich wierszy konfiguracji
    for r in rows:
        if cpu_med_ms is not None:
            r.speedup_vs_cpu = cpu_med_ms / r.wall_med_ms
        r.speedup_vs_opencv = cv_med_ms / r.wall_med_ms

    return rows


def _fmt(val: float | None, fmt: str = ".2f") -> str:
    return "-" if val is None else format(val, fmt)


def print_table(title: str, rows: list[BenchmarkRow]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'res':>10} {'tiles':>6} {'impl':<20} "
        f"{'wall[ms]':>9} {'±std':>6} {'GPU[ms]':>8} "
        f"{'H2D':>6} {'K1':>6} {'K2':>6} {'D2H':>6} "
        f"{'MPix/s':>7} {'xCPU':>6} {'xCV':>6} {'max|d|':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        max_d_s = "-" if r.max_abs_diff_cpu is None else str(r.max_abs_diff_cpu)
        print(
            f"{f'{r.width}x{r.height}':>10} {f'{r.tile_x}x{r.tile_y}':>6} {r.impl:<20} "
            f"{r.wall_med_ms:>9.2f} {r.wall_std_ms:>6.2f} {_fmt(r.gpu_total_med_ms):>8} "
            f"{_fmt(r.h2d_med_ms):>6} {_fmt(r.k1_med_ms):>6} {_fmt(r.k2_med_ms):>6} {_fmt(r.d2h_med_ms):>6} "
            f"{r.mpix_per_s_wall:>7.1f} {_fmt(r.speedup_vs_cpu, '.1f'):>6} "
            f"{_fmt(r.speedup_vs_opencv, '.2f'):>6} {max_d_s:>6}"
        )


def save_csv(path: Path, rows: list[BenchmarkRow]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    print(f"\nZapisano wyniki CSV: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CLAHE (Scenariusz 1 i 2).")
    parser.add_argument("--image", type=Path, default=Path("data/BG_0005.tif"))
    parser.add_argument("--device", choices=("auto", "gpu", "cpu", "all"), default="auto")
    parser.add_argument("--platform", type=int, default=None)
    parser.add_argument("--device-idx", type=int, default=None)
    parser.add_argument("--device-name", type=str, default=None)
    parser.add_argument("--scenarios", nargs="+", choices=("resolutions", "tiles"), default=["resolutions", "tiles"])
    parser.add_argument("--resolutions", nargs="+", default=DEFAULT_RESOLUTIONS)
    parser.add_argument("--base-tile", type=str, default="8x8")
    parser.add_argument("--tiles", nargs="+", default=DEFAULT_TILES)
    parser.add_argument("--tiles-res", type=str, default="orig")
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--cpu-runs", type=int, default=3)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--include-r-per-block", action="store_true")
    parser.add_argument("--r-values", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--csv", type=Path, default=Path("results/benchmark.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_img = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if base_img is None:
        raise FileNotFoundError(f"Nie mozna wczytac obrazu: {args.image}")

    device = select_device(
        device_type=args.device,
        platform_idx=args.platform,
        device_idx=args.device_idx,
        name_filter=args.device_name,
    )
    device_label = device.name.strip()
    print(
        f"Urzadzenie OpenCL: {device_label} "
        f"(CU={device.max_compute_units}, local={device.local_mem_size // 1024} KB, "
        f"maxWG={device.max_work_group_size})"
    )
    print(f"Obraz bazowy: {args.image} ({base_img.shape[1]}x{base_img.shape[0]}), clip={args.clip_limit}")

    all_rows: list[BenchmarkRow] = []

    if "resolutions" in args.scenarios:
        base_tile = parse_pair(args.base_tile)
        res_rows: list[BenchmarkRow] = []
        for spec in args.resolutions:
            w, h = parse_pair(spec, base_img.shape)
            res_rows.extend(benchmark_config("resolutions", resize_image(base_img, w, h), base_tile, device, device_label, args))
        print_table(f"Scenariusz 1: Skalowanie po rozdzielczosci (tiles={args.base_tile})", res_rows)
        all_rows.extend(res_rows)

    if "tiles" in args.scenarios:
        w, h = parse_pair(args.tiles_res, base_img.shape)
        img = resize_image(base_img, w, h)
        tile_rows: list[BenchmarkRow] = []
        for t_spec in args.tiles:
            tile_rows.extend(benchmark_config("tiles", img, parse_pair(t_spec), device, device_label, args))
        print_table(f"Scenariusz 2: Skalowanie po siatce kafelkow (res={w}x{h})", tile_rows)
        all_rows.extend(tile_rows)

    if args.csv and str(args.csv):
        save_csv(args.csv, all_rows)


if __name__ == "__main__":
    main()
