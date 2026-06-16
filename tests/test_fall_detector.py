"""
Tests for the FallDetector's temporal debounce logic.

The detector is the safety-critical decision layer, so we test it with a FAKE
predictor (no trained model / scaler needed) to isolate the consecutive-frame
rule: one high-confidence frame must NOT alert; N in a row must; and the alert
must latch (fire once per event, not every frame).
"""

import numpy as np
import pytest

from core import constants as C
from core.fall_detector import FallDetector


class FakePredictor:
    """Stand-in predictor returning a scripted confidence each call."""

    def __init__(self, confidence):
        self._confidence = confidence

    def set(self, confidence):
        self._confidence = confidence

    def predict(self, window):
        is_fall = self._confidence >= C.DEFAULT_CONFIDENCE_THRESHOLD
        return is_fall, self._confidence


def _kps():
    """Any non-None (17,3) keypoint array; values don't matter to the fake."""
    return np.ones((C.NUM_KEYPOINTS, 3), dtype=np.float32)


def _make_detector(confidence, consecutive=3):
    fake = FakePredictor(confidence)
    det = FallDetector(predictor=fake, consecutive_frames=consecutive)
    return det, fake


def _fill_buffer(det):
    """Push enough low-confidence frames to make the buffer ready."""
    # Temporarily low confidence so no alert during warm-up.
    det.predictor.set(0.0)
    for _ in range(C.SEQUENCE_LENGTH):
        det.process_keypoints(_kps())


def test_single_high_frame_does_not_alert():
    det, fake = _make_detector(90.0, consecutive=3)
    _fill_buffer(det)
    fake.set(90.0)
    result = det.process_keypoints(_kps())
    assert result.is_fall_frame
    assert not result.fall_confirmed  # only 1 in a row


def test_consecutive_frames_trigger_alert():
    det, fake = _make_detector(90.0, consecutive=3)
    _fill_buffer(det)
    fake.set(90.0)
    results = [det.process_keypoints(_kps()) for _ in range(3)]
    assert results[-1].fall_confirmed
    assert results[-1].consecutive_count >= 3


def test_alert_latches_once_per_event():
    det, fake = _make_detector(90.0, consecutive=3)
    _fill_buffer(det)
    fake.set(90.0)
    fired = [det.process_keypoints(_kps()).fall_confirmed for _ in range(8)]
    # Exactly one confirmation despite many high frames.
    assert sum(fired) == 1


def test_streak_resets_on_low_confidence():
    det, fake = _make_detector(90.0, consecutive=3)
    _fill_buffer(det)
    fake.set(90.0)
    det.process_keypoints(_kps())
    det.process_keypoints(_kps())
    fake.set(10.0)  # drop below threshold
    r = det.process_keypoints(_kps())
    assert r.consecutive_count == 0
    assert not r.is_fall_frame


def test_no_person_returns_absent():
    det, _ = _make_detector(90.0)
    r = det.process_keypoints(None)
    assert not r.person_present
    assert r.confidence == 0.0


def test_runtime_config_update():
    det, _ = _make_detector(90.0, consecutive=3)
    det.update_config(confidence_threshold=80.0, consecutive_frames=5)
    assert det.confidence_threshold == 80.0
    assert det.consecutive_frames == 5
