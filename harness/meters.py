"""Energy and memory meters.

Energy is the board power of one GPU, sampled a few times per second and
multiplied by the elapsed time. It does not include CPU or RAM, so treat it
as a lower bound that is comparable between runs on the same machine.
"""
from __future__ import annotations

import os
import resource
import shutil
import subprocess
import threading
import time

import torch


def smi_index(device) -> int | None:
    """Map a torch device string to the GPU index that nvidia-smi uses."""
    if not str(device).startswith("cuda"):
        return None
    idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    parts = [p.strip() for p in visible.split(",") if p.strip()]
    if parts and all(p.isdigit() for p in parts) and idx < len(parts):
        return int(parts[idx])
    return idx


def _nvml_reader(gpu_index: int):
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
    pynvml.nvmlDeviceGetPowerUsage(handle)  # raises if the GPU does not report power
    return lambda: pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW -> W


def _smi_reader(gpu_index: int):
    cmd = ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=power.draw",
           "--format=csv,noheader,nounits"]

    def read():
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
            return float(out.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None
    return read


def power_reader(gpu_index: int | None):
    """A function returning the current power draw in watts, or None if the
    machine cannot report it."""
    if gpu_index is None:
        return None
    try:
        return _nvml_reader(gpu_index)
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        reader = _smi_reader(gpu_index)
        if reader() is not None:
            return reader
    return None


class GpuEnergyMeter:
    """Context manager that measures the energy one GPU uses while it is open.

    After exit, .energy_wh and .avg_power_w hold the result, or None when no
    reading was possible (CPU run, or a GPU without power reporting).
    """

    def __init__(self, gpu_index: int | None, interval_s: float = 0.25, read_watts=None):
        self._read = read_watts if read_watts is not None else power_reader(gpu_index)
        self.interval_s = interval_s
        self.energy_wh = None
        self.avg_power_w = None
        self._samples = []
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        value = self._read()
        if value is not None:
            self._samples.append(value)

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self):
        self._t0 = time.perf_counter()
        if self._read is not None:
            self._sample()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        elapsed = time.perf_counter() - self._t0
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=10)
            self._sample()
        if self._samples:
            self.avg_power_w = sum(self._samples) / len(self._samples)
            self.energy_wh = self.avg_power_w * elapsed / 3600.0
        return False


def reset_peak_memory(device) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device) -> tuple[float, str]:
    """Peak memory and how it was measured.

    On GPU this is the peak tensor memory allocated by PyTorch, which is the
    number that differs between backprop and local rules. On CPU it is the
    peak resident size of the whole process, which is much coarser.
    """
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated(device) / 2**20, "cuda_allocated"
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "process_rss"
