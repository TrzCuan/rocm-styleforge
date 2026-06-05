"""ROCm / MI300X utility functions."""

import torch
import subprocess
import json


def get_device_info() -> dict:
    """Get detailed MI300X device information."""
    if not torch.cuda.is_available():
        return {"error": "No ROCm/CUDA device available"}

    props = torch.cuda.get_device_properties(0)

    info = {
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_gb": props.total_memory / 1024**3,
        "multi_processor_count": props.multi_processor_count,
        "is_amd": "amd" in props.name.lower() or "instinct" in props.name.lower(),
    }

    try:
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            info["rocm_smi"] = json.loads(result.stdout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return info


def optimize_for_mi300x(model) -> None:
    """Apply MI300X-specific optimizations."""
    if not torch.cuda.is_available():
        return

    props = torch.cuda.get_device_properties(0)
    is_mi300 = "mi300" in props.name.lower() or "gfx942" in props.name.lower()

    if is_mi300:
        torch.cuda.set_per_process_memory_fraction(0.95)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("[rocm_utils] MI300X optimizations applied")


def print_device_banner():
    """Print a fancy banner with device info."""
    info = get_device_info()
    hip_ver = torch.version.hip if hasattr(torch.version, "hip") else "N/A"

    banner = f"""
============================================================
        ROCm StyleForge — MI300X
============================================================
  GPU      : {info.get("name", "Unknown")}
  VRAM     : {info.get("total_vram_gb", 0):.1f} GB
  Compute  : CDNA 3 (gfx942)
  ROCm     : {hip_ver}
============================================================
"""
    print(banner)
