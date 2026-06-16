"""
Fall detector — the per-frame orchestrator.

This is the brain of the live system. For each camera frame it:

  1. gets COCO-17 keypoints from the :class:`PoseEstimator`,
  2. turns them into a feature vector (shared feature extractor),
  3. pushes that into the live :class:`SequenceBuffer`,
  4. asks the :class:`Predictor` for a fall probability,
  5. applies **temporal debouncing** — a single high-confidence frame is NOT an
     alert; only ``consecutive_frames`` of them in a row is. This is what
     separates a real fall (person stays down) from a one-frame glitch.

It deliberately knows nothing about cameras, windows, or audio — it consumes a
frame and returns a structured :class:`DetectionResult`. The app layer wires it
to a real camera; tests feed it synthetic frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core import constants as C
from core.feature_extractor import extract_frame_features
from core.sequence_builder import SequenceBuffer
from ml.predictor import Predictor


@dataclass
class DetectionResult:
    """What the detector reports for a single frame."""
    person_present: bool          # was a pose detected this frame
    confidence: float             # fall confidence in percent (0-100)
    is_fall_frame: bool           # did this frame cross the threshold
    fall_confirmed: bool          # did the consecutive-frame rule just fire
    consecutive_count: int        # current streak of fall frames


class FallDetector:
    def __init__(
        self,
        predictor: Predictor | None = None,
        model_name: str = C.DEFAULT_ACTIVE_MODEL,
        confidence_threshold: float = C.DEFAULT_CONFIDENCE_THRESHOLD,
        consecutive_frames: int = C.DEFAULT_CONSECUTIVE_FRAMES,
    ):
        self.predictor = predictor or Predictor(model_name)
        self.confidence_threshold = confidence_threshold
        self.consecutive_frames = consecutive_frames

        self.buffer = SequenceBuffer(C.SEQUENCE_LENGTH)
        self._streak = 0
        self._already_alerted = False  # latches so we fire once per fall event

    # ------------------------------------------------------------------ #
    # Runtime reconfiguration (e.g. from the API's AlertConfig)
    # ------------------------------------------------------------------ #
    def update_config(self, confidence_threshold: float | None = None,
                      consecutive_frames: int | None = None) -> None:
        if confidence_threshold is not None:
            self.confidence_threshold = confidence_threshold
        if consecutive_frames is not None:
            self.consecutive_frames = consecutive_frames

    def reset(self) -> None:
        self.buffer.clear()
        self._streak = 0
        self._already_alerted = False

    # ------------------------------------------------------------------ #
    # Per-frame processing
    # ------------------------------------------------------------------ #
    def process_keypoints(self, keypoints: np.ndarray | None) -> DetectionResult:
        """Process one frame's COCO-17 keypoints (or ``None`` if no person)."""
        if keypoints is None:
            # No person -> decay the streak so a brief detection drop doesn't
            # instantly cancel a genuine fall, but a long absence resets it.
            self._streak = max(0, self._streak - 1)
            if self._streak == 0:
                self._already_alerted = False
            return DetectionResult(False, 0.0, False, False, self._streak)

        features = extract_frame_features(keypoints)
        self.buffer.push(features)

        if not self.buffer.is_ready():
            # Not enough history yet for a reliable sequence prediction.
            return DetectionResult(True, 0.0, False, False, self._streak)

        window = self.buffer.as_window()
        is_fall_frame, confidence = self.predictor.predict(window)
        # Apply the (possibly runtime-updated) threshold rather than the
        # predictor's built-in default.
        is_fall_frame = confidence >= self.confidence_threshold

        fall_confirmed = False
        if is_fall_frame:
            self._streak += 1
            if self._streak >= self.consecutive_frames and not self._already_alerted:
                fall_confirmed = True
                self._already_alerted = True
        else:
            self._streak = 0
            self._already_alerted = False

        return DetectionResult(
            person_present=True,
            confidence=confidence,
            is_fall_frame=is_fall_frame,
            fall_confirmed=fall_confirmed,
            consecutive_count=self._streak,
        )
