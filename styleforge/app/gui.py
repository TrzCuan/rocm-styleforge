"""Minimal GUI for style selection and preview."""

import cv2
import numpy as np
from typing import List


class MinimalGUI:
    """Super lightweight GUI using OpenCV.

    For demo purposes — production use would leverage Qt/GTK.
    """

    def __init__(self, window_name: str = "ROCm StyleForge — MI300X"):
        self.window_name = window_name
        self._style_names: List[str] = []
        self._current_style_idx: int = 0
        self._alpha: float = 1.0
        self._running: bool = False

    def set_styles(self, names: List[str]) -> None:
        self._style_names = names

    def start(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 960, 540)

        if self._style_names:
            cv2.createTrackbar(
                "Style", self.window_name,
                0, len(self._style_names) - 1,
                lambda x: setattr(self, "_current_style_idx", x)
            )

        cv2.createTrackbar(
            "Alpha %", self.window_name,
            100, 100,
            lambda x: setattr(self, "_alpha", x / 100.0)
        )

        self._running = True

    def show(self, frame: np.ndarray) -> bool:
        """Show frame. Returns False if window closed."""
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        style_name = self._style_names[self._current_style_idx] if self._style_names else "default"
        cv2.putText(
            frame_bgr,
            f"Style: {style_name} | Alpha: {self._alpha:.2f}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )

        cv2.imshow(self.window_name, frame_bgr)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            return False
        return True

    @property
    def current_style(self) -> str:
        if not self._style_names:
            return "van_gogh"
        return self._style_names[self._current_style_idx]

    @property
    def alpha(self) -> float:
        return self._alpha

    def stop(self) -> None:
        self._running = False
        cv2.destroyAllWindows()
