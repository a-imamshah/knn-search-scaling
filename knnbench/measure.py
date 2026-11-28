"""Timing and memory measurement with warm-up and repeated trials."""
from __future__ import annotations

import gc
import os
import platform
import time
import tracemalloc

import numpy as np


def time_repeated(fn, warmup: int = 2, repeats: int = 7):
    """Run fn() `warmup` times untimed, then `repeats` timed runs (perf_counter).
    GC is disabled during timed runs to avoid collector noise."""
    for _ in range(warmup):
        fn()
    times = []
    gc_was = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    finally:
        if gc_was:
            gc.enable()
    return np.asarray(times)


def summarize(times: np.ndarray, prefix: str = "t"):
    q25, med, q75 = np.percentile(times, [25, 50, 75])
    return {
        f"{prefix}_median": med,
        f"{prefix}_mean": times.mean(),
        f"{prefix}_std": times.std(ddof=1) if len(times) > 1 else 0.0,
        f"{prefix}_min": times.min(),
        f"{prefix}_q25": q25,
        f"{prefix}_q75": q75,
        f"{prefix}_n": len(times),
    }


def peak_python_alloc(fn):
    """Peak bytes allocated through Python/NumPy allocators while fn() runs.
    NumPy reports its buffers to tracemalloc, so this captures e.g. the score
    matrix of brute-force search. Native FAISS allocations are NOT visible here;
    for FAISS we report index size and RSS deltas instead."""
    gc.collect()
    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return int(peak)


def rss_bytes():
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return -1


def environment_info(threads: int | None):
    info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": threads,
    }
    try:
        import faiss

        info["faiss"] = faiss.__version__
    except Exception:
        info["faiss"] = None
    try:
        from threadpoolctl import threadpool_info

        info["blas"] = [
            {k: d.get(k) for k in ("internal_api", "version", "num_threads", "architecture")}
            for d in threadpool_info()
        ]
    except Exception:
        pass
    try:  # Linux: CPU model and cache sizes
        import subprocess

        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        info["lscpu"] = {
            line.split(":")[0].strip(): line.split(":", 1)[1].strip()
            for line in out.splitlines()
            if any(s in line for s in ("Model name", "L1d", "L2", "L3"))
        }
    except Exception:
        pass
    return info
