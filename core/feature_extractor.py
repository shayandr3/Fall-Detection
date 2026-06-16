"""
Per-frame feature extraction.

This module turns ONE frame's 17 raw keypoints (each an x, y, confidence) into a
single fixed-length feature vector of length ``FEATURE_DIM``. It is the most
safety-critical piece of the project: the exact same function runs on Kaggle
during preprocessing and on the laptop during live inference. If the two ever
diverged, the model would silently see garbage. So both paths call
``extract_frame_features`` here — there is only one implementation.

Design choices that make the features robust:

* **Translation invariance** — coordinates are re-centred on the hip midpoint,
  so where the person stands in the frame doesn't matter.
* **Scale invariance** — coordinates are divided by the torso length
  (shoulder-centre to hip-centre), so distance from the camera doesn't matter.
* **Missing-keypoint handling** — low-confidence keypoints are imputed instead
  of injecting NaNs that would poison the model.
* **Engineered fall cues** — explicit scalars (torso angle, vertical spread,
  etc.) that encode the intuition "a fall = body becomes horizontal / low".
"""

from __future__ import annotations

import numpy as np

from core import constants as C


# --------------------------------------------------------------------------- #
# Frame parsing
# --------------------------------------------------------------------------- #
def frame_to_array(frame_rows: np.ndarray) -> np.ndarray:
    """Convert the (17, 3) raw block for a single frame into a clean array.

    ``frame_rows`` is expected as a (17, 3) array of (x, y, confidence) already
    ordered in COCO-17 order (the preprocessor guarantees the order; the live
    pose estimator builds it directly). Returns the same (17, 3) array with
    dtype float32 — kept separate so callers can reuse it.
    """
    arr = np.asarray(frame_rows, dtype=np.float32).reshape(C.NUM_KEYPOINTS, 3)
    return arr


def _impute_low_confidence(kps: np.ndarray) -> np.ndarray:
    """Replace coordinates of low-confidence keypoints with a sensible fill.

    Strategy: any keypoint below ``MIN_KEYPOINT_CONFIDENCE`` has its (x, y)
    replaced by the mean of the confident keypoints. This keeps the vector free
    of NaNs / wild outliers while signalling "uncertain" through the (untouched)
    confidence channel, which the model also receives.
    """
    kps = kps.copy()
    conf = kps[:, 2]
    good = conf >= C.MIN_KEYPOINT_CONFIDENCE

    if good.sum() == 0:
        # Nothing detected this frame — zero everything; confidence stays low so
        # the model can learn to distrust the frame.
        kps[:, 0] = 0.0
        kps[:, 1] = 0.0
        return kps

    fill_xy = kps[good, :2].mean(axis=0)
    bad = ~good
    kps[bad, 0] = fill_xy[0]
    kps[bad, 1] = fill_xy[1]
    return kps


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
def _normalize(kps: np.ndarray) -> tuple[np.ndarray, float]:
    """Translation + scale normalize the (17, 3) keypoints.

    Returns the normalized (17, 2) coordinates and the torso length used as the
    scale factor (handy for engineered features). Centre = hip midpoint.
    """
    xy = kps[:, :2]

    hip_mid = (xy[C.IDX_L_HIP] + xy[C.IDX_R_HIP]) / 2.0
    shoulder_mid = (xy[C.IDX_L_SHOULDER] + xy[C.IDX_R_SHOULDER]) / 2.0

    centered = xy - hip_mid

    # Torso length is a stable, person-anchored scale. Guard against zero
    # (e.g. all-missing frame) so we never divide by 0.
    torso_len = float(np.linalg.norm(shoulder_mid - hip_mid))
    if torso_len < 1e-3:
        torso_len = 1.0

    normalized = centered / torso_len
    return normalized.astype(np.float32), torso_len


# --------------------------------------------------------------------------- #
# Engineered features
# --------------------------------------------------------------------------- #
def engineered_features(norm_xy: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Compute ``NUM_ENGINEERED`` hand-crafted fall cues from one frame.

    All values are derived from the *normalized* coordinates, so they are
    already translation/scale invariant.

    Returned vector (length 8):
      0 torso_angle      — angle of the torso vector vs the vertical axis (rad).
                           ~0 when upright, ~pi/2 when lying down. The single
                           strongest fall cue.
      1 vertical_spread  — max(y) - min(y) over keypoints. Collapses when a
                           standing body becomes a heap on the floor.
      2 horizontal_spread— max(x) - min(x). Grows as the body goes horizontal.
      3 aspect_ratio     — vertical_spread / horizontal_spread. >1 upright,
                           <1 lying down.
      4 nose_to_hip_y    — vertical offset of the head from the hips. Large
                           positive upright; collapses / inverts in a fall.
      5 ankle_to_hip_y   — vertical offset of ankles from hips.
      6 shoulder_y_mean  — mean shoulder height (normalized). Drops in a fall.
      7 mean_confidence  — average detection confidence of the frame.
    """
    x = norm_xy[:, 0]
    y = norm_xy[:, 1]

    shoulder_mid = (norm_xy[C.IDX_L_SHOULDER] + norm_xy[C.IDX_R_SHOULDER]) / 2.0
    # Hip midpoint is the origin after normalization, so the torso vector is
    # simply the shoulder midpoint.
    torso_vec = shoulder_mid
    # Angle away from the vertical (image y grows downward, so "up" is -y).
    torso_angle = float(np.arctan2(abs(torso_vec[0]), abs(torso_vec[1]) + 1e-6))

    vertical_spread = float(y.max() - y.min())
    horizontal_spread = float(x.max() - x.min())
    aspect_ratio = float(vertical_spread / (horizontal_spread + 1e-6))

    nose_to_hip_y = float(y[C.IDX_NOSE])  # hips at origin
    ankle_mid_y = float((y[C.IDX_L_ANKLE] + y[C.IDX_R_ANKLE]) / 2.0)
    shoulder_y_mean = float((y[C.IDX_L_SHOULDER] + y[C.IDX_R_SHOULDER]) / 2.0)

    mean_conf = float(kps[:, 2].mean())

    return np.array(
        [
            torso_angle,
            vertical_spread,
            horizontal_spread,
            aspect_ratio,
            nose_to_hip_y,
            ankle_mid_y,
            shoulder_y_mean,
            mean_conf,
        ],
        dtype=np.float32,
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def extract_frame_features(frame_rows: np.ndarray) -> np.ndarray:
    """Turn one frame's raw (17, 3) keypoints into a length-FEATURE_DIM vector.

    Layout: [ 34 normalized coords | 17 confidences | 8 engineered ] = 59.

    This is THE function shared by training preprocessing and live inference.
    """
    kps = frame_to_array(frame_rows)
    kps = _impute_low_confidence(kps)
    norm_xy, _ = _normalize(kps)

    coord_feats = norm_xy.reshape(-1)          # 34
    conf_feats = kps[:, 2].astype(np.float32)  # 17
    eng_feats = engineered_features(norm_xy, kps)  # 8

    features = np.concatenate([coord_feats, conf_feats, eng_feats])
    assert features.shape[0] == C.FEATURE_DIM, (
        f"feature length {features.shape[0]} != FEATURE_DIM {C.FEATURE_DIM}"
    )
    return features.astype(np.float32)


def extract_sequence_features(frames: np.ndarray) -> np.ndarray:
    """Apply :func:`extract_frame_features` to every frame of a clip.

    ``frames`` is (T, 17, 3). Returns (T, FEATURE_DIM).
    """
    return np.stack([extract_frame_features(f) for f in frames], axis=0)
