"""
Augmentation for pose keypoint sequences.

Operates on RAW keypoint clips — arrays shaped ``(T, 17, 3)`` of
(x, y, confidence) in pixel space — *before* feature extraction. Augmenting the
raw skeleton (rather than the extracted features) is what lets a transform like
"mirror left/right" stay physically meaningful.

These are only ever applied to the TRAINING split, and only used inside the
preprocessor / notebooks on Kaggle. Each function is pure (returns a new array)
and takes an explicit ``rng`` so runs are reproducible.

The goal is to fight the class imbalance (535 fall vs 273 no_fall clips) and to
make the models robust to camera noise, distance, and left/right orientation.
"""

from __future__ import annotations

import numpy as np

from core import constants as C


def add_jitter(clip: np.ndarray, rng: np.random.Generator, sigma: float = 3.0) -> np.ndarray:
    """Add Gaussian pixel noise to the (x, y) coordinates.

    Simulates the small frame-to-frame wobble of a real pose estimator.
    Confidence channel is left untouched.
    """
    out = clip.copy()
    noise = rng.normal(0.0, sigma, size=out[:, :, :2].shape).astype(np.float32)
    out[:, :, :2] += noise
    return out


def random_scale(clip: np.ndarray, rng: np.random.Generator,
                 low: float = 0.85, high: float = 1.15) -> np.ndarray:
    """Scale the skeleton about its own centroid (simulates camera distance).

    Feature extraction is already scale-invariant, but scaling here still
    diversifies the raw confidence/aspect interplay and the jitter magnitude.
    """
    out = clip.copy()
    factor = float(rng.uniform(low, high))
    xy = out[:, :, :2]
    centroid = xy.reshape(-1, 2).mean(axis=0)
    out[:, :, :2] = (xy - centroid) * factor + centroid
    return out


def horizontal_flip(clip: np.ndarray, frame_width: float | None = None) -> np.ndarray:
    """Mirror the skeleton left<->right.

    Two things must happen for a correct mirror:
      1. x -> (width - x), so the body flips across the vertical axis.
      2. Left/right keypoint pairs swap (a mirrored left shoulder IS the right
         shoulder), otherwise the skeleton's topology is broken.
    """
    out = clip.copy()

    if frame_width is None:
        # Mirror about the clip's own x-range when we don't know the frame size.
        x = out[:, :, 0]
        frame_width = float(x.min() + x.max())
    out[:, :, 0] = frame_width - out[:, :, 0]

    # Swap symmetric COCO pairs by name so we don't hard-code fragile indices.
    pairs = [
        ("Left Eye", "Right Eye"),
        ("Left Ear", "Right Ear"),
        ("Left Shoulder", "Right Shoulder"),
        ("Left Elbow", "Right Elbow"),
        ("Left Wrist", "Right Wrist"),
        ("Left Hip", "Right Hip"),
        ("Left Knee", "Right Knee"),
        ("Left Ankle", "Right Ankle"),
    ]
    for a, b in pairs:
        ia, ib = C.KP[a], C.KP[b]
        out[:, [ia, ib], :] = out[:, [ib, ia], :]
    return out


def time_warp(clip: np.ndarray, rng: np.random.Generator,
              low: float = 0.8, high: float = 1.2) -> np.ndarray:
    """Speed up / slow down the clip by resampling along the time axis.

    Makes the models robust to falls that happen faster or slower than average.
    Linear interpolation between frames.
    """
    T = clip.shape[0]
    factor = float(rng.uniform(low, high))
    new_T = max(C.SEQUENCE_LENGTH, int(round(T * factor)))

    src_idx = np.linspace(0, T - 1, num=new_T)
    lo = np.floor(src_idx).astype(int)
    hi = np.clip(lo + 1, 0, T - 1)
    frac = (src_idx - lo).astype(np.float32)[:, None, None]

    warped = clip[lo] * (1.0 - frac) + clip[hi] * frac
    return warped.astype(np.float32)


def augment_clip(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a random subset of augmentations to one clip.

    Used to synthesise extra samples for the minority class. Always returns a
    valid ``(T', 17, 3)`` clip.
    """
    out = clip
    if rng.random() < 0.5:
        out = horizontal_flip(out)
    if rng.random() < 0.7:
        out = add_jitter(out, rng)
    if rng.random() < 0.5:
        out = random_scale(out, rng)
    if rng.random() < 0.4:
        out = time_warp(out, rng)
    return out
