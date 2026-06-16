"""
Live pose estimation — webcam frame  ->  COCO-17 keypoints.

At inference time we don't have the dataset's pre-extracted keypoints; we have a
camera. MediaPipe Pose gives us 33 landmarks per frame, but the models were
trained on the dataset's 17 COCO keypoints. This module bridges that gap: it
runs MediaPipe and selects/reorders exactly the 17 landmarks the model expects
(via ``MEDIAPIPE_TO_COCO``), in pixel coordinates, with a confidence channel —
producing the SAME ``(17, 3)`` array shape the feature extractor consumes during
training.
"""

from __future__ import annotations

import numpy as np

from core import constants as C


class PoseEstimator:
    """Thin wrapper over MediaPipe Pose that emits COCO-17 keypoints."""

    def __init__(self, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 model_complexity: int = 1):
        # Imported here so importing this module doesn't hard-require mediapipe
        # in environments that only do training.
        import mediapipe as mp

        self._mp_pose = mp.solutions.pose
        self._mp_drawing = mp.solutions.drawing_utils
        self.pose = self._mp_pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
        )
        self._last_landmarks = None  # kept for optional skeleton drawing

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Run pose on one BGR frame.

        Returns a ``(17, 3)`` array of (x_px, y_px, confidence) in COCO-17 order,
        or ``None`` if no person was detected.
        """
        import cv2

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.pose.process(frame_rgb)

        if not results.pose_landmarks:
            self._last_landmarks = None
            return None

        self._last_landmarks = results.pose_landmarks
        landmarks = results.pose_landmarks.landmark

        kps = np.zeros((C.NUM_KEYPOINTS, 3), dtype=np.float32)
        for coco_idx, mp_idx in enumerate(C.MEDIAPIPE_TO_COCO):
            lm = landmarks[mp_idx]
            # MediaPipe gives normalized [0,1] coords -> back to pixels so the
            # scale matches the dataset (feature extractor normalizes anyway,
            # but keeping pixel space makes the two sources consistent).
            kps[coco_idx, 0] = lm.x * w
            kps[coco_idx, 1] = lm.y * h
            # MediaPipe 'visibility' is our confidence proxy.
            kps[coco_idx, 2] = lm.visibility
        return kps

    def draw(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Overlay the full MediaPipe skeleton on the frame (for the display)."""
        if self._last_landmarks is not None:
            self._mp_drawing.draw_landmarks(
                frame_bgr,
                self._last_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
            )
        return frame_bgr

    def close(self) -> None:
        self.pose.close()
