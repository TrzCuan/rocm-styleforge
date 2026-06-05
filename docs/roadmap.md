# ROCm StyleForge — Roadmap

## v0.2.0 (Current)
- [x] Core AdaIN pipeline
- [x] VGG-19 encoder with pretrained weights
- [x] Lightweight ResNet decoder (1.2M params)
- [x] Multi-style blending (up to 8 concurrent)
- [x] FP16 mixed precision
- [x] Virtual camera output (v4l2loopback)
- [x] Minimal OpenCV GUI
- [x] MI300X benchmark suite

## v0.3.0 (Next)
- [ ] Custom HIP kernels for AdaIN (CDNA3 MFMA)
- [ ] Grid sampling HIP kernel
- [ ] Temporal consistency via optical flow
- [ ] Style interpolation slider in GUI
- [ ] Windows virtual camera (DirectShow)

## v0.4.0 (Future)
- [ ] MIGraphX AOT compilation
- [ ] ONNX export for cross-platform
- [ ] TensorRT-ROCm integration
- [ ] Custom style training script
- [ ] Real-time style from video file

## v1.0.0 (Stable)
- [ ] Full documentation
- [ ] PyPI release
- [ ] Pre-built Docker images on DockerHub
- [ ] CI/CD pipeline
- [ ] Community style gallery
