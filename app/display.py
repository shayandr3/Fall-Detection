"""
On-screen display / HUD.

Draws the live monitoring overlay onto each frame: the fall-confidence bar, the
current status (MONITORING / FALL!), the active model, and FPS. Pure OpenCV
drawing — isolated here so the detection logic stays headless and testable.
"""

from __future__ import annotations

from core import constants as C

# BGR colours
_GREEN = (0, 200, 0)
_RED = (0, 0, 255)
_YELLOW = (0, 215, 255)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)


class Display:
    def __init__(self, window_name: str = "Fall Detection Monitor",
                 model_name: str = C.DEFAULT_ACTIVE_MODEL):
        self.window_name = window_name
        self.model_name = model_name

    def render(self, frame, result, fps: float = 0.0, alert_active: bool = False):
        """Draw the HUD onto ``frame`` (a BGR image) and return it."""
        import cv2

        h, w = frame.shape[:2]

        # --- status banner ---
        if alert_active:
            banner, colour = "FALL DETECTED!", _RED
        elif not result.person_present:
            banner, colour = "NO PERSON", _YELLOW
        else:
            banner, colour = "MONITORING", _GREEN

        cv2.rectangle(frame, (0, 0), (w, 40), _BLACK, -1)
        cv2.putText(frame, banner, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)

        # --- confidence bar ---
        conf = result.confidence
        bar_w = int((w - 20) * min(conf, 100.0) / 100.0)
        cv2.rectangle(frame, (10, h - 40), (w - 10, h - 20), _WHITE, 1)
        bar_colour = _RED if conf >= C.DEFAULT_CONFIDENCE_THRESHOLD else _GREEN
        cv2.rectangle(frame, (10, h - 40), (10 + bar_w, h - 20), bar_colour, -1)
        cv2.putText(frame, f"fall conf: {conf:5.1f}%  streak: {result.consecutive_count}",
                    (10, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1)

        # --- footer info ---
        cv2.putText(frame, f"model: {self.model_name}", (10, h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1)
        cv2.putText(frame, f"{fps:4.1f} FPS", (w - 90, h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1)
        return frame

    def show(self, frame) -> bool:
        """Display the frame. Returns False if the user pressed 'q' to quit."""
        import cv2

        cv2.imshow(self.window_name, frame)
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    def close(self) -> None:
        import cv2
        cv2.destroyAllWindows()
