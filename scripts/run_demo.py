#!/usr/bin/env python3
"""ROCm StyleForge — Interactive Demo

Usage: python scripts/run_demo.py --style van_gogh
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from styleforge import StyleForge, Pipeline
from styleforge.app import CameraCapture, MinimalGUI
from styleforge.utils import print_device_banner


def main():
    parser = argparse.ArgumentParser(description="ROCm StyleForge Demo")
    parser.add_argument("--style", type=str, default="van_gogh", help="Style name")
    parser.add_argument("--resolution", type=str, default="1920x1080", help="WxH")
    parser.add_argument("--fps", type=int, default=60, help="Target FPS")
    parser.add_argument("--fp16", action="store_true", default=True, help="Use FP16")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark mode")
    args = parser.parse_args()

    w, h = map(int, args.resolution.split("x"))

    print_device_banner()

    print("[demo] Initializing StyleForge engine...")
    forge = StyleForge(fp16=args.fp16)
    print(f"[demo] Device: {forge.device}")
    print(f"[demo] VRAM: {forge.vram_total:.1f} GB total, {forge.vram_used:.2f} GB used")

    if args.benchmark:
        from styleforge.utils import benchmark_stylizer, print_benchmark_table
        dummy = torch.randn(1, 3, 256, 256, device=forge.device)
        forge.style_cache["bench"] = forge.encoder(dummy)
        results = benchmark_stylizer(forge)
        print_benchmark_table(results)
        return

    print(f"[demo] Loading style: {args.style}")
    dummy_style = torch.randn(1, 3, 256, 256, device=forge.device)
    forge.style_cache[args.style] = forge.encoder(dummy_style)

    pipeline = Pipeline(forge, resolution=(w, h), fps_target=args.fps)

    print(f"[demo] Starting camera at {w}x{h} @ {args.fps}fps...")
    camera = CameraCapture(resolution=(w, h), fps=args.fps)
    camera.start()

    gui = MinimalGUI()
    gui.set_styles([args.style])
    gui.start()

    print("[demo] Running! Press 'q' to quit.")

    try:
        frame_count = 0
        while True:
            frame = camera.read()
            if frame is None:
                continue

            result = pipeline.process_frame(frame, gui.current_style, gui.alpha)

            if not gui.show(result):
                break

            frame_count += 1
            if frame_count % 30 == 0:
                print(f"\r[demo] FPS: {pipeline.current_fps:.1f}", end="", flush=True)

    except KeyboardInterrupt:
        print("\n[demo] Interrupted.")
    finally:
        camera.stop()
        gui.stop()
        print(f"\n[demo] Done. Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
