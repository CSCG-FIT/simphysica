"""Small OpenCV window used by the first interactive renderer path."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DisplayEvent:
    quit: bool = False
    toggle_pause: bool = False


class OpenCVDisplay:
    """Present RGBA frames in a native OpenCV window."""

    def __init__(self, title: str = "solver renderer") -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV is required for --window; install opencv-python"
            ) from exc
        self._cv2 = cv2
        self.title = title
        self._closed = False
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)

    @property
    def closed(self) -> bool:
        return self._closed

    def present(
        self, rgba: np.ndarray, overlay_text: str | None = None
    ) -> DisplayEvent:
        if self._closed:
            return DisplayEvent(quit=True)
        if rgba.size == 0:
            return DisplayEvent()

        cv2 = self._cv2
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        if overlay_text:
            y = 26
            for line in overlay_text.splitlines():
                cv2.putText(
                    bgra,
                    line,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 0, 255),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    bgra,
                    line,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                y += 24
        cv2.imshow(self.title, bgra)
        key = cv2.waitKey(1) & 0xFF

        try:
            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = 0
        if visible < 1 or key in (27, ord("q"), ord("Q")):
            self._closed = True
            return DisplayEvent(quit=True)
        if key == ord(" "):
            return DisplayEvent(toggle_pause=True)
        return DisplayEvent()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
        self._cv2.destroyWindow(self.title)
