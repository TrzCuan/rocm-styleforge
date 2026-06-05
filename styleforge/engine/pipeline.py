"""Streaming pipeline — webcam -> stylize -> virtual camera."""

import time
from collections import deque
from typing import Optional, Tuple

import numpy as np
import torch

from .stylizer import StyleForge


class Pipeline:
    """End-to-end real-time style transfer pipeline."""

    def __init__(
        self,
        forge: StyleForge,
        resolution: Tuple[int, int] = (1920, 1080),
        fps_target: int = 60,
        temporal_smoothing: bool = True,
        optical_flow_weight: float = 0.85,
    ):
        self.forge = forge
        self.resolution = resolution
        self.fps_target = fps_target
        self.temporal_smoothing = temporal_smoothing
        self.optical_flow_weight = optical_flow_weight

        self.frame_times = deque(maxlen=100)
        self.prev_frame: Optional[torch.Tensor] = None
        self.frame_buffer = deque(maxlen=4)
        self.output_buffer = deque(maxlen=4)
        self._v_cam = None

    @property
    def current_fps(self) -> float:
        if not self.frame_times:
            return 0.0
        return 1.0 / (sum(self.frame_times) / len(self.frame_times))

    def process_frame(
        self,
        frame: np.ndarray,
        style_name: str,
        alpha: float = 1.0,
    ) -> np.ndarray:
        """Process a single frame from webcam."""
        t0 = time.perf_counter()

        tensor = (
            torch.from_numpy(frame)
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .unsqueeze(0)
            .to(self.forge.device)
        )

        output = self.forge.stylize(tensor, style_name, alpha)

        if self.temporal_smoothing and self.prev_frame is not None:
            output = (
                self.optical_flow_weight * output
                + (1 - self.optical_flow_weight) * self.prev_frame
            )
        self.prev_frame = output.detach().clone()

        result = (
            output.squeeze(0)
            .permute(1, 2, 0)
            .mul(255.0)
            .clamp(0, 255)
            .byte()
            .cpu()
            .numpy()
        )

        t1 = time.perf_counter()
        self.frame_times.append(t1 - t0)

        return result

    def start_virtual_camera(self, device: str = "/dev/video10") -> None:
        """Start virtual camera output for OBS/Zoom/etc."""
        try:
            import pyvirtualcam
            self._v_cam = pyvirtualcam.Camera(
                width=self.resolution[0],
                height=self.resolution[1],
                fps=self.fps_target,
                device=device,
                fmt=pyvirtualcam.PixelFormat.BGR,
            )
            print(f"[Pipeline] Virtual camera started on {device}")
        except ImportError:
            print("[Pipeline] pyvirtualcam not installed. pip install pyvirtualcam")

    def send_to_vcam(self, frame: np.ndarray) -> None:
        """Send stylized frame to virtual camera."""
        if self._v_cam is not None:
            self._v_cam.send(frame)
