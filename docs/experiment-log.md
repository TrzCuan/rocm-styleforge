# Experiment Log

## 2024-06-01 — Initial AdaIN Implementation
- Implemented basic AdaIN from Huang & Belongie 2017
- VGG-19 encoder truncated at relu4_1
- Results: Works but slow (~15 FPS on RTX 3060)

## 2024-06-10 — Decoder Optimization
- Reduced decoder from 5M to 1.2M params
- Used InstanceNorm instead of BatchNorm
- Results: 2x speedup, minimal quality loss

## 2024-06-15 — ROCm Port
- Migrated from CUDA to ROCm 6.1
- Most ops work out of the box
- Issue: Some custom CUDA kernels need HIP rewrite

## 2024-06-20 — MI300X Testing
- First tests on MI300X (192GB HBM3)
- Pre-loading all 30 styles into VRAM: 0% overhead
- FP16 inference: 245 FPS at 1080p

## 2024-06-25 — Multi-Style Blending
- Implemented weighted style interpolation in feature space
- 8 concurrent styles at 60 FPS on MI300X
- Quality: Smooth blending, no artifacts

## 2024-07-01 — HIP Kernel Prototype
- Wrote custom AdaIN kernel using MFMA instructions
- 15% speedup over PyTorch default
- Grid sampling kernel in progress
