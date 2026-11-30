from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    import pyopencl as cl
except ImportError as exc:
    cl = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


KERNELS_DIR = Path(__file__).resolve().parent.parent / "kernels"
BINS = 256


@dataclass(frozen=True)
class DeviceInfo:
    platform_idx: int
    device_idx: int
    platform_name: str
    device_name: str
    device_type: str
    compute_units: int
    max_work_group_size: int
    local_mem_bytes: int
    global_mem_bytes: int


def _require_pyopencl() -> None:
    if cl is None:
        raise RuntimeError(
            "Brak pyopencl. Zainstaluj zaleznosci: pip install -r requirements.txt"
        ) from _IMPORT_ERROR


def _device_type_str(dev_type: int) -> str:
    if dev_type & cl.device_type.GPU:
        return "GPU"
    if dev_type & cl.device_type.CPU:
        return "CPU"
    if dev_type & cl.device_type.ACCELERATOR:
        return "ACCELERATOR"
    return "OTHER"


def list_devices() -> list[DeviceInfo]:
    _require_pyopencl()
    result: list[DeviceInfo] = []
    for p_idx, platform in enumerate(cl.get_platforms()):
        for d_idx, device in enumerate(platform.get_devices()):
            result.append(
                DeviceInfo(
                    platform_idx=p_idx,
                    device_idx=d_idx,
                    platform_name=platform.name.strip(),
                    device_name=device.name.strip(),
                    device_type=_device_type_str(device.type),
                    compute_units=int(device.max_compute_units),
                    max_work_group_size=int(device.max_work_group_size),
                    local_mem_bytes=int(device.local_mem_size),
                    global_mem_bytes=int(device.global_mem_size),
                )
            )
    return result


def select_device(
    device_type: str = "auto",
    platform_idx: int | None = None,
    device_idx: int | None = None,
    name_filter: str | None = None,
) -> Any:
    _require_pyopencl()
    platforms = cl.get_platforms()
    if not platforms:
        raise RuntimeError("Nie znaleziono zadnej platformy OpenCL.")

    candidates: list[tuple[int, int, Any, Any]] = []
    for p_idx, platform in enumerate(platforms):
        if platform_idx is not None and p_idx != platform_idx:
            continue
        for d_idx, device in enumerate(platform.get_devices()):
            if device_idx is not None and d_idx != device_idx:
                continue
            if name_filter:
                needle = name_filter.lower()
                haystack = f"{platform.name} {device.name}".lower()
                if needle not in haystack:
                    continue
            candidates.append((p_idx, d_idx, platform, device))

    if not candidates:
        raise RuntimeError("Nie znaleziono pasujacego urzadzenia OpenCL.")

    dt = device_type.lower()
    if dt == "gpu":
        filtered = [c for c in candidates if c[3].type & cl.device_type.GPU]
    elif dt == "cpu":
        filtered = [c for c in candidates if c[3].type & cl.device_type.CPU]
    elif dt == "auto":
        gpus = [c for c in candidates if c[3].type & cl.device_type.GPU]
        filtered = gpus if gpus else candidates
    elif dt == "all":
        filtered = candidates
    else:
        raise ValueError(f"Nieznany device_type: {device_type!r}")

    if not filtered:
        raise RuntimeError(f"Brak urzadzenia typu '{device_type}'.")

    return filtered[0][3]


def _event_ms(event: Any) -> float:
    return (event.profile.end - event.profile.start) * 1e-6


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


class OpenCLCLAHE:
    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        variant: str = "baseline",
        replication_r: int = 8,
        hist_local_size: int = 256,
        interp_local_size: tuple[int, int] = (16, 16),
        device: Any | None = None,
        device_type: str = "auto",
        platform_idx: int | None = None,
        device_idx: int | None = None,
        name_filter: str | None = None,
    ) -> None:
        _require_pyopencl()
        if variant not in ("baseline", "r_per_block"):
            raise ValueError("variant musi byc 'baseline' lub 'r_per_block'.")

        self.clip_limit = float(clip_limit)
        self.tile_grid_size = (int(tile_grid_size[0]), int(tile_grid_size[1]))
        self.variant = variant
        self.replication_r = int(replication_r)

        self.device = device or select_device(
            device_type=device_type,
            platform_idx=platform_idx,
            device_idx=device_idx,
            name_filter=name_filter,
        )
        self.context = cl.Context([self.device])
        self.queue = cl.CommandQueue(
            self.context,
            properties=cl.command_queue_properties.PROFILING_ENABLE,
        )

        max_wg = int(self.device.max_work_group_size)
        self.hist_local_size = min(int(hist_local_size), max_wg)

        lx, ly = int(interp_local_size[0]), int(interp_local_size[1])
        while lx * ly > max_wg and lx > 1 and ly > 1:
            lx //= 2
            ly //= 2
        self.interp_local_size = (lx, ly)

        if self.variant == "r_per_block":
            needed_bytes = ((BINS + 1) * self.replication_r + BINS) * 4
            avail_bytes = int(self.device.local_mem_size)
            if needed_bytes > avail_bytes:
                raise ValueError(
                    f"R={self.replication_r} przekracza local_mem_size ({avail_bytes} B)."
                )

        self._build_programs()

    def _build_programs(self) -> None:
        if self.variant == "baseline":
            hist_src = (KERNELS_DIR / "hist_baseline.cl").read_text(encoding="utf-8")
            hist_opts = [f"-D BINS={BINS}"]
            hist_kernel_name = "clahe_hist_baseline"
        else:
            hist_src = (KERNELS_DIR / "hist_r_per_block.cl").read_text(encoding="utf-8")
            hist_opts = [f"-D BINS={BINS}", f"-D R={self.replication_r}"]
            hist_kernel_name = "clahe_hist_r_per_block"

        interp_src = (KERNELS_DIR / "interp.cl").read_text(encoding="utf-8")
        interp_opts = [f"-D BINS={BINS}"]

        self._hist_prog = cl.Program(self.context, hist_src).build(options=hist_opts)
        self._interp_prog = cl.Program(self.context, interp_src).build(options=interp_opts)

        self._hist_kernel = getattr(self._hist_prog, hist_kernel_name)
        self._interp_kernel = self._interp_prog.clahe_interp

    @staticmethod
    def _pad_image(img: np.ndarray, tile_x: int, tile_y: int) -> tuple[np.ndarray, int, int]:
        h, w = img.shape
        if h % tile_y == 0 and w % tile_x == 0:
            ph = pw = 0
        else:
            ph, pw = tile_y - h % tile_y, tile_x - w % tile_x
        if ph == 0 and pw == 0:
            padded = np.ascontiguousarray(img, dtype=np.uint8)
        else:
            padded = np.ascontiguousarray(
                np.pad(img, ((0, ph), (0, pw)), mode="reflect"),
                dtype=np.uint8,
            )
        tile_h = (h + ph) // tile_y
        tile_w = (w + pw) // tile_x
        return padded, tile_w, tile_h

    def apply(
        self,
        img: np.ndarray,
        return_timings: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
        if img.ndim != 2 or img.dtype != np.uint8:
            raise ValueError("Oczekiwany obraz 2D uint8.")

        t0 = time.perf_counter()
        orig_h, orig_w = img.shape
        tile_x, tile_y = self.tile_grid_size

        img_orig = np.ascontiguousarray(img, dtype=np.uint8)
        img_padded, tile_w, tile_h = self._pad_image(img_orig, tile_x, tile_y)
        pad_h, pad_w = img_padded.shape

        mf = cl.mem_flags
        d_padded = cl.Buffer(self.context, mf.READ_ONLY, size=img_padded.nbytes)
        d_orig = (
            d_padded
            if (pad_h == orig_h and pad_w == orig_w)
            else cl.Buffer(self.context, mf.READ_ONLY, size=img_orig.nbytes)
        )
        d_luts = cl.Buffer(
            self.context,
            mf.READ_WRITE,
            size=tile_y * tile_x * BINS * np.dtype(np.float32).itemsize,
        )
        d_out = cl.Buffer(self.context, mf.WRITE_ONLY, size=img_orig.nbytes)

        ev_h2d_1 = cl.enqueue_copy(self.queue, d_padded, img_padded, is_blocking=False)
        ev_h2d_2 = None
        if d_orig is not d_padded:
            ev_h2d_2 = cl.enqueue_copy(self.queue, d_orig, img_orig, is_blocking=False)

        hist_global = (tile_x * self.hist_local_size, tile_y)
        hist_local = (self.hist_local_size, 1)
        ev_k1 = self._hist_kernel(
            self.queue,
            hist_global,
            hist_local,
            d_padded,
            d_luts,
            np.int32(pad_w),
            np.int32(pad_h),
            np.int32(tile_w),
            np.int32(tile_h),
            np.int32(tile_x),
            np.int32(tile_y),
            np.float32(self.clip_limit),
        )

        lx, ly = self.interp_local_size
        interp_global = (_round_up(orig_w, lx), _round_up(orig_h, ly))
        interp_local = (lx, ly)
        ev_k2 = self._interp_kernel(
            self.queue,
            interp_global,
            interp_local,
            d_orig,
            d_luts,
            d_out,
            np.int32(orig_w),
            np.int32(orig_h),
            np.int32(tile_w),
            np.int32(tile_h),
            np.int32(tile_x),
            np.int32(tile_y),
        )

        out = np.empty_like(img_orig)
        ev_d2h = cl.enqueue_copy(self.queue, out, d_out, is_blocking=True)
        wall_ms = (time.perf_counter() - t0) * 1e3

        if not return_timings:
            return out

        h2d_ms = _event_ms(ev_h2d_1) + (_event_ms(ev_h2d_2) if ev_h2d_2 is not None else 0.0)
        k1_ms = _event_ms(ev_k1)
        k2_ms = _event_ms(ev_k2)
        d2h_ms = _event_ms(ev_d2h)
        timings = {
            "h2d_ms": h2d_ms,
            "kernel1_ms": k1_ms,
            "kernel2_ms": k2_ms,
            "d2h_ms": d2h_ms,
            "total_gpu_ms": h2d_ms + k1_ms + k2_ms + d2h_ms,
            "wall_ms": wall_ms,
        }
        return out, timings
