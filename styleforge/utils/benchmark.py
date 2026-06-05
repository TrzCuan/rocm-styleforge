"""Benchmarking utilities for MI300X."""

import time
import torch
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class BenchmarkResult:
    resolution: Tuple[int, int]
    fps: float
    latency_ms: float
    vram_used_gb: float
    gpu_util_pct: float


def benchmark_stylizer(
    stylizer,
    resolutions: List[Tuple[int, int]] = None,
    warmup: int = 100,
    iterations: int = 1000,
) -> List[BenchmarkResult]:
    """Comprehensive MI300X benchmark across resolutions."""
    if resolutions is None:
        resolutions = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]

    results = []

    if "benchmark_style" not in stylizer.style_cache:
        dummy_style = torch.randn(1, 3, 256, 256, device=stylizer.device)
        stylizer.style_cache["benchmark_style"] = stylizer.encoder(dummy_style)

    for w, h in resolutions:
        frame = torch.randn(1, 3, h, w, device=stylizer.device)

        for _ in range(warmup):
            _ = stylizer.stylize(frame, "benchmark_style")

        if stylizer.device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = stylizer.stylize(frame, "benchmark_style")
            if stylizer.device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

        avg_latency = np.mean(times)
        fps = 1000.0 / avg_latency

        results.append(BenchmarkResult(
            resolution=(w, h),
            fps=round(fps, 1),
            latency_ms=round(avg_latency, 2),
            vram_used_gb=round(stylizer.vram_used, 2),
            gpu_util_pct=0.0,
        ))

    return results


def print_benchmark_table(results: List[BenchmarkResult]) -> None:
    """Pretty-print benchmark results."""
    print()
    print("=" * 60)
    print("  ROCm StyleForge — MI300X Benchmark")
    print("=" * 60)
    print(f"{'Resolution':<16} {'FPS':>8} {'Latency':>10} {'VRAM':>8}")
    print("-" * 60)

    for r in results:
        w, h = r.resolution
        print(f"{w}x{h:<10} {r.fps:>7.1f} {r.latency_ms:>7.2f}ms {r.vram_used_gb:>6.1f}GB")

    print("=" * 60)
