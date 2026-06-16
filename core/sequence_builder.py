"""
Sequence assembly — turning a stream/clip of per-frame feature vectors into the
fixed-shape tensors the models expect.

Two consumers, two helpers:

* **Training (offline, on Kaggle)** — :func:`windows_from_clip` slides a fixed
  window over a whole clip's feature matrix, producing many overlapping
  ``(SEQUENCE_LENGTH, FEATURE_DIM)`` samples.

* **Live inference (online, on the laptop)** — :class:`SequenceBuffer` is a ring
  buffer that keeps the most recent ``SEQUENCE_LENGTH`` frames so the detector
  can ask "given everything up to now, is this a fall?" every frame.

The Random Forest can't consume a 2-D sequence, so :func:`flatten_for_rf`
aggregates a window into a single feature row (mean / std / min / max / last
over time). Sequence models (GRU, Transformer) consume the window as-is.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from core import constants as C


# --------------------------------------------------------------------------- #
# Offline: clip -> training windows
# --------------------------------------------------------------------------- #
def windows_from_clip(
    feature_matrix: np.ndarray,
    seq_len: int = C.SEQUENCE_LENGTH,
    stride: int = C.WINDOW_STRIDE,
) -> np.ndarray:
    """Slide a window over a clip's (T, FEATURE_DIM) features.

    Returns ``(N, seq_len, FEATURE_DIM)``. If the clip is shorter than
    ``seq_len`` it is left-padded by repeating the first frame, yielding exactly
    one window (we never drop a labelled clip just because it's short).
    """
    T = feature_matrix.shape[0]

    if T < seq_len:
        pad = np.repeat(feature_matrix[:1], seq_len - T, axis=0)
        padded = np.concatenate([pad, feature_matrix], axis=0)
        return padded[np.newaxis, :, :]

    windows = []
    start = 0
    while start + seq_len <= T:
        windows.append(feature_matrix[start : start + seq_len])
        start += stride

    # Make sure the very end of the clip is always represented (the fall often
    # finishes at the last frames). Add a final window flush to the end if the
    # stride skipped past it.
    if (T - seq_len) % stride != 0:
        windows.append(feature_matrix[T - seq_len : T])

    return np.stack(windows, axis=0)


# --------------------------------------------------------------------------- #
# Random-Forest aggregation
# --------------------------------------------------------------------------- #
def flatten_for_rf(window: np.ndarray) -> np.ndarray:
    """Aggregate a (seq_len, FEATURE_DIM) window into one RF feature row.

    The RF has no notion of time, so we summarise each feature channel across
    the window with five statistics — mean, std, min, max, and last value.
    Output length = FEATURE_DIM * 5.
    """
    mean = window.mean(axis=0)
    std = window.std(axis=0)
    mn = window.min(axis=0)
    mx = window.max(axis=0)
    last = window[-1]
    return np.concatenate([mean, std, mn, mx, last]).astype(np.float32)


def flatten_batch_for_rf(windows: np.ndarray) -> np.ndarray:
    """Vectorised :func:`flatten_for_rf` over ``(N, seq_len, FEATURE_DIM)``."""
    mean = windows.mean(axis=1)
    std = windows.std(axis=1)
    mn = windows.min(axis=1)
    mx = windows.max(axis=1)
    last = windows[:, -1, :]
    return np.concatenate([mean, std, mn, mx, last], axis=1).astype(np.float32)


# Length of an RF feature row, exposed for sanity checks / model metadata.
RF_FEATURE_DIM = C.FEATURE_DIM * 5


# --------------------------------------------------------------------------- #
# Online: live ring buffer
# --------------------------------------------------------------------------- #
class SequenceBuffer:
    """Fixed-length ring buffer of the most recent per-frame feature vectors.

    Used by the live detector. Push one feature vector per camera frame; once
    the buffer is full it always holds the last ``seq_len`` frames, oldest
    first — exactly the layout the sequence models trained on.

    Before the buffer fills up, :meth:`is_ready` returns ``False`` and the
    detector should not attempt a prediction.
    """

    def __init__(self, seq_len: int = C.SEQUENCE_LENGTH):
        self.seq_len = seq_len
        self._buf: deque[np.ndarray] = deque(maxlen=seq_len)

    def push(self, feature_vec: np.ndarray) -> None:
        self._buf.append(np.asarray(feature_vec, dtype=np.float32))

    def is_ready(self) -> bool:
        return len(self._buf) == self.seq_len

    def as_window(self) -> np.ndarray:
        """Return the current contents as ``(seq_len, FEATURE_DIM)``.

        If the buffer isn't full yet it is left-padded by repeating the oldest
        frame, so callers always get a valid window shape.
        """
        frames = list(self._buf)
        if len(frames) < self.seq_len:
            pad = [frames[0]] * (self.seq_len - len(frames)) if frames else (
                [np.zeros(C.FEATURE_DIM, dtype=np.float32)] * self.seq_len
            )
            frames = pad + frames
        return np.stack(frames, axis=0)

    def clear(self) -> None:
        self._buf.clear()
