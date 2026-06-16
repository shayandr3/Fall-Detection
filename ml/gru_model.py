"""
GRU sequence classifier.

A compact bidirectional GRU that reads a window of per-frame pose features and
predicts fall vs no-fall. Chosen because a fall is fundamentally a *temporal*
pattern — upright posture collapsing to the ground over ~1 second — which a
recurrent net captures naturally while staying small enough to train on
Kaggle's GPU and run on a CPU laptop.

The class records the constructor hyper-parameters in ``self.config`` so a
checkpoint can be saved and rebuilt without the caller having to remember the
exact dimensions (see :func:`save` / :func:`load`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from core import constants as C


class GRUClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = C.FEATURE_DIM,
        hidden_size: int = C.GRU_HIDDEN_SIZE,
        num_layers: int = C.GRU_NUM_LAYERS,
        dropout: float = C.GRU_DROPOUT,
        num_classes: int = len(C.CLASS_NAMES),
        bidirectional: bool = True,
    ):
        super().__init__()
        self.config = {
            "input_dim": input_dim,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "num_classes": num_classes,
            "bidirectional": bidirectional,
        }

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        directions = 2 if bidirectional else 1
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * directions),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * directions, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is (B, SEQUENCE_LENGTH, FEATURE_DIM). Returns (B, num_classes) logits."""
        out, _ = self.gru(x)
        # Use the last timestep's representation (the moment the fall completes
        # carries the most signal). With a bi-GRU this concatenates both
        # directions automatically.
        last = out[:, -1, :]
        return self.head(last)

    # ------------------------------------------------------------------ #
    # Persistence — config travels with the weights.
    # ------------------------------------------------------------------ #
    def save(self, path) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "GRUClassifier":
        ckpt = torch.load(path, map_location=map_location)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model
