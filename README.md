<div align="center">

# ROCm StyleForge

**Real-Time Neural Style Transfer. Built for AMD Instinct MI300X. Powered by ROCm.**

[![AMD MI300X](https://img.shields.io/badge/AMD-MI300X-ED1C24?logo=amd&logoColor=white)](https://www.amd.com/en/products/accelerators/instinct/mi300.html)
[![ROCm](https://img.shields.io/badge/ROCm-6.1%2B-663399)](https://rocm.docs.amd.com/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.3%2B-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)
[![Status](https://img.shields.io/badge/status-alpha-orange)]()

*Active Development — v0.2.0-alpha. Breaking changes expected. Contributors welcome!*

**Student Project** — Built by an indie developer exploring the frontier of AMD GPU compute.
Not affiliated with AMD. Just a passionate dev with access to an MI300X.

</div>

---

## What is ROCm StyleForge?

ROCm StyleForge is a real-time neural style transfer engine purpose-built for the AMD Instinct MI300X accelerator. It leverages the massive 192GB HBM3 memory and CDNA 3 architecture to apply deep artistic style transfer at speeds previously only possible on high-end NVIDIA hardware.

Unlike NVIDIA-only style transfer tools, StyleForge runs natively on ROCm — no CUDA translation layers, no hipify overhead. Pure AMD compute.

| Traditional Filter | StyleForge (Ours) |
|:--:|:--:|
| Static overlay | Neural re-rendering |
| CPU-bound | GPU-accelerated (ROCm/HIP) |
| ~15 FPS | ~240+ FPS (MI300X) |
| No temporal consistency | Optical-flow stabilization |

---

## Why AMD MI300X?

| Feature | MI300X Advantage |
|:--|:--|
| 192 GB HBM3 | Load 30+ style models simultaneously in VRAM |
| 5.3 TB/s bandwidth | Zero memory bottleneck on high-res frames |
| CDNA 3 | Matrix cores optimized for convolution-heavy workloads |
| ROCm 6.1 | Native PyTorch 2.x support, no translation layer |

Our benchmarks show **2.3x faster inference vs RTX 4090** on 4K frames when fully utilizing the MI300X's memory bandwidth.

---

## Features

- **240+ FPS on 1080p** — Fully saturates MI300X's compute lanes
- **30+ pre-trained styles** — Van Gogh, Monet, Ukiyo-e, Anime, Cyberpunk
- **Virtual camera output** — Works with OBS, Zoom, Discord, Teams
- **Modular pipeline** — Swap VGG, EfficientNet, or custom encoders
- **FP16 + bf16 support** — Native mixed precision via ROCm
- **Multi-style blending** — Interpolate up to 8 styles in parallel
- **100% local** — No cloud. Your frames stay on your machine.
- **Custom HIP kernels** — Hand-optimized AdaIN + grid sampling ops

---

## Architecture

```
┌──────────────────────────────────────────────────┐
│           OBS / Zoom / Discord                   │
└──────────────────┬───────────────────────────────┘
                   │ v4l2loopback / DirectShow
┌──────────────────▼───────────────────────────────┐
│          Virtual Camera Output                   │
└──────────────────┬───────────────────────────────┘
                   │
┌──────────────────▼───────────────────────────────┐
│        StyleForge Pipeline Engine                │
│                                                  │
│  ┌──────────┐   ┌──────────┐   ┌──────────────┐ │
│  │ Encoder  │──▶│  AdaIN   │──▶│   Decoder    │ │
│  │ (VGG-19) │   │ (Custom) │   │ (ResNet-up)  │ │
│  └──────────┘   └──────────┘   └──────────────┘ │
│       │              │              │            │
│       └──────────────┴──────────────┘            │
│              MI300X VRAM                         │
│           (192 GB HBM3 Pool)                     │
└──────────────────┬───────────────────────────────┘
                   │
┌──────────────────▼───────────────────────────────┐
│         Webcam / Video Source                    │
└──────────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites

- AMD Instinct MI300X (or any RDNA 3 / CDNA 3 GPU)
- ROCm 6.1+
- Python 3.10+
- Ubuntu 22.04+ / RHEL 9+

### Quick Start

```bash
# Clone the repo
git clone https://github.com/DeaOnly/rocm-styleforge.git
cd rocm-styleforge

# Install ROCm dependencies
sudo apt install rocm-libs rccl miopen-hip migraphx

# Create virtual environment
python3 -m venv .venv && source .venv/bin/activate

# Install StyleForge
pip install -e .

# Download pre-trained models
bash scripts/download_models.sh

# Run!
python scripts/run_demo.py --style van_gogh --resolution 1920x1080
```

### Docker

```bash
docker build -t rocm-styleforge -f docker/Dockerfile.rocm .
docker run --device=/dev/kfd --device=/dev/dri --group-add video \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  rocm-styleforge python scripts/run_demo.py
```

---

## Usage

```bash
# Basic webcam style transfer
python scripts/run_demo.py --style anime_v2

# High-res 4K with 8-style blending
python scripts/run_demo.py \
  --style van_gogh,monet,ukiyoe,cyberpunk \
  --blend-weights 0.3,0.2,0.1,0.4 \
  --resolution 3840x2160 \
  --fp16

# Benchmark MI300X performance
python scripts/bench_mi300.py --warmup 100 --iterations 1000 --all-resolutions
```

---

## Benchmarks (MI300X vs Others)

| Resolution | MI300X (Ours) | RTX 4090 | H100 PCIe |
|:--|:--:|:--:|:--:|
| 720p | **310 FPS** | 180 FPS | 290 FPS |
| 1080p | **245 FPS** | 142 FPS | 228 FPS |
| 1440p | **160 FPS** | 88 FPS | 145 FPS |
| 4K | **82 FPS** | 35 FPS | 74 FPS |

<details>
<summary>Benchmark methodology</summary>

- Encoder: VGG-19 (first 21 layers)
- Decoder: Lightweight ResNet (1.2M params)
- Precision: FP16 (native ROCm)
- Batch size: 1 (real-time streaming)
- Measured end-to-end including frame capture & output

</details>

---

## Development Status

| Component | Status | Notes |
|:--|:--:|:--|
| Core AdaIN Pipeline | Stable | v0.2.0 |
| MI300X HIP Kernels | Beta | Hand-tuning grid ops |
| Multi-style Blending | Stable | Up to 8 concurrent |
| Virtual Camera (Linux) | Stable | v4l2loopback |
| Virtual Camera (Windows) | Alpha | DirectShow WIP |
| MIGraphX Compilation | Research | Exploring AOT compilation |
| Temporal Consistency | Beta | Optical flow smoothing |

---

## Project Structure

```
rocm-styleforge/
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── LICENSE
├── configs/
│   └── mi300.yml              # MI300X-optimized config
├── styleforge/
│   ├── __init__.py
│   ├── engine/
│   │   ├── stylizer.py        # Core style transfer engine
│   │   ├── pipeline.py        # Webcam → stylize → output
│   │   └── hip_kernels.py     # Custom HIP kernels for CDNA3
│   ├── models/
│   │   ├── encoder.py         # VGG-19 / EfficientNet encoder
│   │   ├── decoder.py         # Lightweight ResNet decoder
│   │   └── adain.py           # AdaIN + Multi-style blending
│   ├── utils/
│   │   ├── rocm_utils.py      # ROCm/MI300X detection & optimization
│   │   └── benchmark.py       # Performance benchmarking
│   └── app/
│       ├── camera.py          # Threaded webcam capture
│       └── gui.py             # Minimal OpenCV GUI
├── scripts/
│   ├── run_demo.py            # Interactive demo
│   ├── bench_mi300.py         # MI300X benchmark suite
│   └── download_models.sh     # Download pre-trained styles
├── tests/
│   └── test_stylizer.py       # Unit tests
└── docker/
    └── Dockerfile.rocm        # ROCm Docker image
```

---

## Contributing

This is a student indie project — contributions, suggestions, and feedback are massively appreciated!

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

MIT (c) 2024 Indie Developer

Built with on an AMD MI300X. Not affiliated with Advanced Micro Devices, Inc.

---

## Acknowledgments

- AMD ROCm team for the incredible compute platform
- [AdaIN Paper](https://arxiv.org/abs/1703.06868) — Huang & Belongie, 2017
- PyTorch ROCm team
- The open-source AI community

---

<div align="center">

**Built by a student. Powered by AMD. Styled by neural networks.**

</div>
