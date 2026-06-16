"""
PyTorch Dataset / DataLoader helpers for the sequence models.

Thin wrappers around the in-memory ``(N, SEQUENCE_LENGTH, FEATURE_DIM)`` tensors
produced by :mod:`data.preprocessor`. Kept separate from the trainers so the GRU
and Transformer share the exact same data plumbing (and class-imbalance
handling), guaranteeing a fair comparison.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from core import constants as C


class SequenceDataset(Dataset):
    """Wraps feature windows + integer labels as tensors."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def _class_balanced_sampler(y: np.ndarray) -> WeightedRandomSampler:
    """Sampler that draws each class with equal probability per batch.

    Even after clip-level augmentation the window counts can drift (longer clips
    yield more windows), so we balance again at the batch level.
    """
    y = np.asarray(y)
    class_counts = np.bincount(y, minlength=len(C.CLASS_NAMES)).astype(np.float64)
    class_counts[class_counts == 0] = 1.0
    weights = (1.0 / class_counts)[y]
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(y),
        replacement=True,
    )


def make_loaders(
    data: dict,
    batch_size: int = C.BATCH_SIZE,
    balance: bool = True,
):
    """Build train/val/test DataLoaders from a processed-data dict.

    ``data`` is what :func:`data.preprocessor.load_processed` returns.
    The train loader uses a class-balanced sampler; val/test are plain.
    """
    train_ds = SequenceDataset(data["X_train"], data["y_train"])
    val_ds = SequenceDataset(data["X_val"], data["y_val"])
    test_ds = SequenceDataset(data["X_test"], data["y_test"])

    if balance:
        sampler = _class_balanced_sampler(data["y_train"])
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
