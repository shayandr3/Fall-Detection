"""
Tests for windowing and the live sequence buffer.

Cover the offline window generator (shapes, short-clip padding) and the online
ring buffer (readiness, ordering, padding) plus the RF aggregation length.
"""

import numpy as np

from core import constants as C
from core.sequence_builder import (
    windows_from_clip,
    flatten_for_rf,
    flatten_batch_for_rf,
    RF_FEATURE_DIM,
    SequenceBuffer,
)


def _feat_matrix(T):
    return np.arange(T * C.FEATURE_DIM, dtype=np.float32).reshape(T, C.FEATURE_DIM)


def test_windows_shape_long_clip():
    fm = _feat_matrix(100)
    w = windows_from_clip(fm, seq_len=C.SEQUENCE_LENGTH, stride=C.WINDOW_STRIDE)
    assert w.ndim == 3
    assert w.shape[1:] == (C.SEQUENCE_LENGTH, C.FEATURE_DIM)
    assert w.shape[0] >= 1


def test_short_clip_pads_to_one_window():
    fm = _feat_matrix(C.SEQUENCE_LENGTH - 5)
    w = windows_from_clip(fm)
    assert w.shape == (1, C.SEQUENCE_LENGTH, C.FEATURE_DIM)


def test_last_frames_always_covered():
    fm = _feat_matrix(100)
    w = windows_from_clip(fm, seq_len=30, stride=15)
    # The final window must end on the very last frame.
    np.testing.assert_array_equal(w[-1, -1], fm[-1])


def test_rf_flatten_length():
    window = _feat_matrix(C.SEQUENCE_LENGTH)
    row = flatten_for_rf(window)
    assert row.shape == (RF_FEATURE_DIM,)
    assert RF_FEATURE_DIM == C.FEATURE_DIM * 5


def test_rf_flatten_batch_matches_single():
    windows = np.stack([_feat_matrix(C.SEQUENCE_LENGTH) for _ in range(4)])
    batch = flatten_batch_for_rf(windows)
    assert batch.shape == (4, RF_FEATURE_DIM)
    np.testing.assert_allclose(batch[0], flatten_for_rf(windows[0]), rtol=1e-5)


def test_buffer_readiness_and_order():
    buf = SequenceBuffer(seq_len=5)
    assert not buf.is_ready()
    for i in range(5):
        buf.push(np.full(C.FEATURE_DIM, i, dtype=np.float32))
    assert buf.is_ready()
    window = buf.as_window()
    assert window.shape == (5, C.FEATURE_DIM)
    # Oldest first: row 0 came from push(0), row 4 from push(4).
    assert window[0, 0] == 0
    assert window[-1, 0] == 4


def test_buffer_pads_before_full():
    buf = SequenceBuffer(seq_len=5)
    buf.push(np.full(C.FEATURE_DIM, 7, dtype=np.float32))
    window = buf.as_window()
    assert window.shape == (5, C.FEATURE_DIM)
    # Padded by repeating the only frame.
    assert (window == 7).all()
