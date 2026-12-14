"""Generator wykresow z wynikow benchmarku (results/benchmark.csv).

Uzycie (z katalogu glownego repo):
    python src/plot_benchmark.py
    python src/plot_benchmark.py --csv results/benchmark.csv --out-dir results/plots
    python src/plot_benchmark.py --show
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np


def _to_float(val: str) -> float | None:
    return None if val == "" else float(val)


def _to_int(val: str) -> int | None:
    return None if val == "" else int(val)


def load_rows(csv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "scenario": raw["scenario"],
                    "device": raw["device"],
                    "impl": raw["impl"],
                    "r": _to_int(raw["r"]),
                    "width": int(raw["width"]),
                    "height": int(raw["height"]),
                    "mpix": float(raw["mpix"]),
                    "tile_x": int(raw["tile_x"]),
                    "tile_y": int(raw["tile_y"]),
                    "clip_limit": float(raw["clip_limit"]),
                    "runs": int(raw["runs"]),
                    "wall_med_ms": float(raw["wall_med_ms"]),
                    "wall_std_ms": float(raw["wall_std_ms"]),
                    "gpu_total_med_ms": _to_float(raw["gpu_total_med_ms"]),
                    "h2d_med_ms": _to_float(raw["h2d_med_ms"]),
                    "k1_med_ms": _to_float(raw["k1_med_ms"]),
                    "k2_med_ms": _to_float(raw["k2_med_ms"]),
                    "d2h_med_ms": _to_float(raw["d2h_med_ms"]),
                    "mpix_per_s_wall": float(raw["mpix_per_s_wall"]),
                    "mpix_per_s_gpu": _to_float(raw["mpix_per_s_gpu"]),
                    "speedup_vs_cpu": _to_float(raw["speedup_vs_cpu"]),
                    "speedup_vs_opencv": _to_float(raw["speedup_vs_opencv"]),
                    "max_abs_diff_cpu": _to_int(raw["max_abs_diff_cpu"]),
                    "mae_cpu": _to_float(raw["mae_cpu"]),
                }
            )
    return rows


def _unique_ordered(seq: list) -> list:
    seen = set()
    out = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _gpu_device_label(rows: list[dict]) -> str:
    for r in rows:
        if r["impl"].startswith("ocl_"):
            return r["device"]
    return "OpenCL"


def _impl_label(impl: str) -> str:
    labels = {
        "cpu_numpy": "CPU (MyCLAHE NumPy)",
        "opencv": "CPU (OpenCV C++)",
        "ocl_baseline": "OpenCL (baseline)",
    }
    if impl in labels:
        return labels[impl]
    if impl.startswith("ocl_r_per_block_"):
        return f"OpenCL ({impl.removeprefix('ocl_')})"
    return impl


def plot_resolutions_time_throughput(rows: list[dict], out_dir: Path, plt) -> None:
    res_rows = [r for r in rows if r["scenario"] == "resolutions"]
    if not res_rows:
        return

    res_keys = _unique_ordered([(r["width"], r["height"], r["mpix"]) for r in res_rows])
    res_labels = [f"{w}x{h}\n({mp:.1f} MP)" for w, h, mp in res_keys]
    impls = _unique_ordered([r["impl"] for r in res_rows])
    x = np.arange(len(res_keys))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    gpu_name = _gpu_device_label(res_rows)
    tile_s = f"{res_rows[0]['tile_x']}x{res_rows[0]['tile_y']}"

    for impl in impls:
        by_res = {(r["width"], r["height"]): r for r in res_rows if r["impl"] == impl}
        y_time = [by_res[(w, h)]["wall_med_ms"] for w, h, _ in res_keys if (w, h) in by_res]
        y_err = [by_res[(w, h)]["wall_std_ms"] for w, h, _ in res_keys if (w, h) in by_res]
        y_tp = [by_res[(w, h)]["mpix_per_s_wall"] for w, h, _ in res_keys if (w, h) in by_res]
        xs = [i for i, (w, h, _) in enumerate(res_keys) if (w, h) in by_res]

        ax1.errorbar(xs, y_time, yerr=y_err, marker="o", capsize=3, linewidth=2, label=_impl_label(impl))
        ax2.plot(xs, y_tp, marker="o", linewidth=2, label=_impl_label(impl))

        if impl.startswith("ocl_"):
            y_tp_gpu = [by_res[(w, h)]["mpix_per_s_gpu"] for w, h, _ in res_keys if (w, h) in by_res]
            if all(v is not None for v in y_tp_gpu):
                ax2.plot(
                    xs,
                    y_tp_gpu,
                    marker="s",
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.8,
                    label=f"{_impl_label(impl)} (tylko GPU)",
                )

    ax1.set_yscale("log")
    ax1.set_title(f"Czas wykonania vs rozdzielczosc (tiles={tile_s})")
    ax1.set_ylabel("Czas wall [ms] (skala log)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(res_labels, fontsize=9)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.set_title(f"Przepustowosc vs rozdzielczosc ({gpu_name})")
    ax2.set_ylabel("Przepustowosc [MPix/s]")
    ax2.set_xticks(x)
    ax2.set_xticklabels(res_labels, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "01_resolutions_time_throughput.png", dpi=180)


def plot_gpu_breakdown(rows: list[dict], out_dir: Path, plt) -> None:
    res_rows = [r for r in rows if r["scenario"] == "resolutions" and r["impl"].startswith("ocl_")]
    if not res_rows:
        return

    ocl_impls = _unique_ordered([r["impl"] for r in res_rows])
    # Jesli jest kilka wariantow OpenCL, bierzemy bazowy (lub generujemy dla kazdego)
    for impl in ocl_impls:
        sub = [r for r in res_rows if r["impl"] == impl]
        labels = [f"{r['width']}x{r['height']}" for r in sub]
        x = np.arange(len(sub))

        h2d = np.array([r["h2d_med_ms"] or 0.0 for r in sub])
        k1 = np.array([r["k1_med_ms"] or 0.0 for r in sub])
        k2 = np.array([r["k2_med_ms"] or 0.0 for r in sub])
        d2h = np.array([r["d2h_med_ms"] or 0.0 for r in sub])
        gpu_sum = h2d + k1 + k2 + d2h
        host = np.maximum(np.array([r["wall_med_ms"] for r in sub]) - gpu_sum, 0.0)

        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        parts = [
            ("H2D (transfer -> GPU)", h2d, "#4C72B0"),
            ("K1 (histogram + LUT)", k1, "#55A868"),
            ("K2 (interpolacja)", k2, "#C44E52"),
            ("D2H (transfer -> CPU)", d2h, "#8172B3"),
            ("Narzut hosta (padding + alloc)", host, "#CCB974"),
        ]
        bottom = np.zeros_like(h2d)
        for name, vals, color in parts:
            ax.bar(x, vals, bottom=bottom, label=name, color=color, width=0.58)
            bottom += vals

        for xi, total in zip(x, bottom):
            ax.text(xi, total + bottom.max() * 0.015, f"{total:.2f} ms", ha="center", va="bottom", fontsize=9)

        ax.set_title(f"Rozbicie czasu {_impl_label(impl)} — {sub[0]['device']} (tiles={sub[0]['tile_x']}x{sub[0]['tile_y']})")
        ax.set_ylabel("Czas [ms]")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, bottom.max() * 1.15)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left")

        fig.tight_layout()
        suffix = "" if len(ocl_impls) == 1 else f"_{impl}"
        fig.savefig(out_dir / f"02_resolutions_gpu_breakdown{suffix}.png", dpi=180)


def plot_tiles_scaling(rows: list[dict], out_dir: Path, plt) -> None:
    tile_rows = [r for r in rows if r["scenario"] == "tiles"]
    if not tile_rows:
        return

    tile_keys = _unique_ordered([(r["tile_x"], r["tile_y"]) for r in tile_rows])
    tile_labels = [f"{tx}x{ty}\n({tx * ty} blk)" for tx, ty in tile_keys]
    x = np.arange(len(tile_keys))
    res_s = f"{tile_rows[0]['width']}x{tile_rows[0]['height']}"
    gpu_name = _gpu_device_label(tile_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Lewy panel: czas K1 (histogram) w funkcji siatki kafelkow
    ocl_impls = _unique_ordered([r["impl"] for r in tile_rows if r["impl"].startswith("ocl_")])
    for impl in ocl_impls:
        by_t = {(r["tile_x"], r["tile_y"]): r for r in tile_rows if r["impl"] == impl}
        xs = [i for i, k in enumerate(tile_keys) if k in by_t]
        k1_vals = [by_t[k]["k1_med_ms"] for k in tile_keys if k in by_t]
        ax1.plot(xs, k1_vals, marker="o", linewidth=2, label=f"{_impl_label(impl)} — K1")
        for xi, val in zip(xs, k1_vals):
            ax1.annotate(f"{val:.2f}", (xi, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)

    ax1.set_title(f"Skalowanie Kernela 1 (histogram) vs siatka kafelkow\n({res_s}, {gpu_name})")
    ax1.set_ylabel("Czas K1 [ms]")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tile_labels, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    # Prawy panel: porownanie wall_ms dla OpenCV i wariantow OpenCL
    fast_impls = _unique_ordered([r["impl"] for r in tile_rows if r["impl"] != "cpu_numpy"])
    width = 0.72 / max(len(fast_impls), 1)
    for idx, impl in enumerate(fast_impls):
        by_t = {(r["tile_x"], r["tile_y"]): r for r in tile_rows if r["impl"] == impl}
        vals = [by_t[k]["wall_med_ms"] if k in by_t else 0.0 for k in tile_keys]
        errs = [by_t[k]["wall_std_ms"] if k in by_t else 0.0 for k in tile_keys]
        offset = (idx - (len(fast_impls) - 1) / 2) * width
        bars = ax2.bar(x + offset, vals, width=width, yerr=errs, capsize=3, label=_impl_label(impl))
        for b, v in zip(bars, vals):
            if v > 0:
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    ax2.set_title(f"Calkowity czas (wall) vs siatka kafelkow ({res_s})")
    ax2.set_ylabel("Czas wall [ms]")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tile_labels, fontsize=9)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "03_tiles_scaling.png", dpi=180)


def plot_speedup(rows: list[dict], out_dir: Path, plt) -> None:
    res_rows = [
        r for r in rows
        if r["scenario"] == "resolutions" and r["impl"] != "cpu_numpy" and r["speedup_vs_cpu"] is not None
    ]
    if not res_rows:
        return

    res_keys = _unique_ordered([(r["width"], r["height"]) for r in res_rows])
    res_labels = [f"{w}x{h}" for w, h in res_keys]
    impls = _unique_ordered([r["impl"] for r in res_rows])
    x = np.arange(len(res_keys))

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    width = 0.72 / max(len(impls), 1)
    for idx, impl in enumerate(impls):
        by_res = {(r["width"], r["height"]): r for r in res_rows if r["impl"] == impl}
        vals = [by_res[k]["speedup_vs_cpu"] if k in by_res else 0.0 for k in res_keys]
        offset = (idx - (len(impls) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=_impl_label(impl))
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}x", ha="center", va="bottom", fontsize=8)

    ax.set_title(f"Przyspieszenie wzgledem CPU (MyCLAHE NumPy) — {_gpu_device_label(res_rows)}")
    ax.set_ylabel("Speedup [x]")
    ax.set_xticks(x)
    ax.set_xticklabels(res_labels)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "04_resolutions_speedup.png", dpi=180)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generator wykresow z results/benchmark.csv")
    parser.add_argument("--csv", type=Path, default=Path("results/benchmark.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    parser.add_argument("--show", action="store_true", help="Wyswietl wykresy w oknach matplotlib.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not args.csv.exists():
        raise FileNotFoundError(f"Brak pliku CSV: {args.csv}. Uruchom najpierw src/benchmark.py.")

    rows = load_rows(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plot_resolutions_time_throughput(rows, args.out_dir, plt)
    plot_gpu_breakdown(rows, args.out_dir, plt)
    plot_tiles_scaling(rows, args.out_dir, plt)
    plot_speedup(rows, args.out_dir, plt)

    saved = sorted(args.out_dir.glob("*.png"))
    print(f"Wygenerowano {len(saved)} wykresy w {args.out_dir}:")
    for p in saved:
        print(f"  - {p}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
