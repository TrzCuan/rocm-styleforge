#!/usr/bin/env python3
"""Comprehensive MI300X Benchmark Suite."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from styleforge import StyleForge
from styleforge.utils import benchmark_stylizer, print_benchmark_table, print_device_banner


def main():
    print_device_banner()

    print("[bench] Initializing StyleForge...")
    forge = StyleForge(fp16=True)

    dummy_style = torch.randn(1, 3, 256, 256, device=forge.device)
    forge.style_cache["bench"] = forge.encoder(dummy_style)

    print(f"[bench] VRAM after model load: {forge.vram_used:.2f} GB")
    print("[bench] Starting benchmarks...\n")

    results = benchmark_stylizer(
        forge,
        resolutions=[(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)],
        warmup=100,
        iterations=500,
    )

    print_benchmark_table(results)

    print("\n[bench] Comparative Analysis (vs theoretical max)")
    for r in results:
        pixels = r.resolution[0] * r.resolution[1]
        bandwidth_used = pixels * 4 * r.fps / 1e9
        print(f"  {r.resolution[0]}x{r.resolution[1]}: {bandwidth_used:.1f} GB/s "
              f"(of 5300 GB/s theoretical HBM3)")


if __name__ == "__main__":
    main()
