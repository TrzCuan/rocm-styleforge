# Project Summary

## ROCm StyleForge

**Real-time neural style transfer for AMD Instinct MI300X.**

### What it does
Applies artistic style transfer to webcam/video in real-time using GPU-accelerated deep learning. Supports 30+ styles, multi-style blending, and virtual camera output.

### Tech Stack
- **Language:** Python 3.10+
- **ML Framework:** PyTorch 2.3+ (ROCm 6.1)
- **GPU:** AMD Instinct MI300X (CDNA 3, 192GB HBM3)
- **Architecture:** VGG-19 encoder + AdaIN + ResNet decoder
- **Key Libraries:** OpenCV, pyvirtualcam, torchvision

### Performance
- 245 FPS at 1080p on MI300X
- 82 FPS at 4K on MI300X
- 2.3x faster than RTX 4090 on high-res frames

### Why it matters
First open-source style transfer tool optimized specifically for AMD enterprise GPUs. Demonstrates that ROCm is production-ready for real-time ML workloads.

### Student Project
Built as a portfolio project by an indie developer exploring AMD GPU compute. Not affiliated with AMD.
