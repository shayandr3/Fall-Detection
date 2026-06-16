"""
Camera capture wrapper.

A small convenience layer over ``cv2.VideoCapture`` so the main loop can iterate
frames Pythonically and not worry about backend quirks (failed grabs, cleanup).
Supports a webcam index or a video-file path — the latter is handy for replaying
a recorded clip through the live pipeline during testing.
"""

from __future__ import annotations


class Camera:
    def __init__(self, source: int | str = 0, width: int | None = None,
                 height: int | None = None):
        import cv2

        self.source = source
        self.cap = cv2.VideoCapture(source)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open video source {source!r}. "
                f"Check the camera index or file path."
            )

    def read(self):
        """Grab one frame. Returns the BGR frame or ``None`` at end/failure."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        return frame

    def frames(self):
        """Generator yielding frames until the stream ends."""
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    @property
    def fps(self) -> float:
        import cv2
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else 25.0

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
