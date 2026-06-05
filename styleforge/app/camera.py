"""Webcam capture with MI300X-optimized frame pipeline."""

import cv2
import numpy as np
from threading import Thread, Event
from queue import Queue
from typing import Optional, Tuple


class CameraCapture:
    """High-performance webcam capture.

    Uses separate thread to avoid blocking GPU pipeline.
    """

    def __init__(
        self,
        device_id: int = 0,
        resolution: Tuple[int, int] = (1920, 1080),
        fps: int = 60,
        buffer_size: int = 4,
    ):
        self.device_id = device_id
        self.resolution = resolution
        self.target_fps = fps
        self.buffer: Queue = Queue(maxsize=buffer_size)
        self._stop_event = Event()
        self._thread: Optional[Thread] = None
        self._cap = None

    def start(self) -> None:
        self._cap = cv2.VideoCapture(self.device_id)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        self._stop_event.clear()
        self._thread = Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.buffer.full():
                    self.buffer.get_nowait()
                self.buffer.put(frame)

    def read(self) -> Optional[np.ndarray]:
        if self.buffer.empty():
            return None
        return self.buffer.get()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()
