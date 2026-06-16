"""
Tests for the per-frame feature extractor.

These lock in the contract every other layer depends on: the output length, the
NaN-free guarantee, and the two invariances (translation, scale) that make the
features generalise. If someone changes FEATURE_DIM or the normalization, these
fail loudly.
"""

import numpy as np
import pytest

from core import constants as C
from core.feature_extractor import extract_frame_features, extract_sequence_features


def _synthetic_standing_pose() -> np.ndarray:
    """A plausible upright skeleton as (17, 3) pixel keypoints, conf=1."""
    rng = np.random.default_rng(0)
    kps = np.zeros((C.NUM_KEYPOINTS, 3), dtype=np.float32)
    # Rough vertical layout: head high (small y), ankles low (large y).
    ys = np.linspace(50, 400, C.NUM_KEYPOINTS)
    kps[:, 0] = 320 + rng.normal(0, 5, C.NUM_KEYPOINTS)
    kps[:, 1] = ys
    kps[:, 2] = 1.0
    return kps


def test_output_length_matches_feature_dim():
    feats = extract_frame_features(_synthetic_standing_pose())
    assert feats.shape == (C.FEATURE_DIM,)


def test_no_nans_even_with_all_missing():
    kps = np.zeros((C.NUM_KEYPOINTS, 3), dtype=np.float32)  # all conf 0
    feats = extract_frame_features(kps)
    assert not np.isnan(feats).any()
    assert np.isfinite(feats).all()


def test_translation_invariance():
    kps = _synthetic_standing_pose()
    shifted = kps.copy()
    shifted[:, 0] += 100  # shift right
    shifted[:, 1] += 60   # shift down
    a = extract_frame_features(kps)
    b = extract_frame_features(shifted)
    # Normalized coordinate block (first 34) must be ~unchanged.
    np.testing.assert_allclose(a[:C.NUM_COORD_FEATURES],
                               b[:C.NUM_COORD_FEATURES], atol=1e-4)


def test_scale_invariance():
    kps = _synthetic_standing_pose()
    scaled = kps.copy()
    scaled[:, :2] *= 1.7  # zoom in
    a = extract_frame_features(kps)
    b = extract_frame_features(scaled)
    np.testing.assert_allclose(a[:C.NUM_COORD_FEATURES],
                               b[:C.NUM_COORD_FEATURES], atol=1e-3)


def test_sequence_shape():
    frames = np.stack([_synthetic_standing_pose() for _ in range(12)])
    seq = extract_sequence_features(frames)
    assert seq.shape == (12, C.FEATURE_DIM)


def test_low_confidence_keypoints_imputed():
    kps = _synthetic_standing_pose()
    kps[5, 2] = 0.0  # mark one keypoint as undetected
    kps[5, :2] = 99999  # garbage coords
    feats = extract_frame_features(kps)
    assert np.isfinite(feats).all()
