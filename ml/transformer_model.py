"""
Transformer sequence classifier.

A small encoder-only Transformer over the window of per-frame pose features.
Where the GRU reads the sequence step by step, self-attention lets every frame
attend to every other frame directly — useful for relating the "upright before"
frames to the "on the ground after" frames regardless of how far apart they are
in the window. Included as a stronger alternative to benchmark against the GRU
and Random Forest via MLflow.

Like the GRU model, hyper-parameters are stored in ``self.config`` so a
checkpoint is fully self-describing.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from core import constants as C


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (adds order information)."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = C.FEATURE_DIM,
        d_model: int = C.TRANSFORMER_D_MODEL,
        nhead: int = C.TRANSFORMER_NHEAD,
        num_layers: int = C.TRANSFORMER_NUM_LAYERS,
        dim_feedforward: int = C.TRANSFORMER_DIM_FF,
        dropout: float = C.TRANSFORMER_DROPOUT,
        num_classes: int = len(C.CLASS_NAMES),
    ):
        super().__init__()
        self.config = {
            "input_dim": input_dim,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "num_classes": num_classes,
        }

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=C.SEQUENCE_LENGTH + 1)

        # Learnable [CLS] token whose final state summarises the window.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is (B, SEQUENCE_LENGTH, FEATURE_DIM). Returns (B, num_classes) logits."""
        B = x.size(0)
        h = self.input_proj(x)                                  # (B, L, d_model)
        cls = self.cls_token.expand(B, -1, -1)                  # (B, 1, d_model)
        h = torch.cat([cls, h], dim=1)                          # prepend CLS
        h = self.pos_enc(h)
        h = self.encoder(h)
        return self.head(h[:, 0])                               # CLS representation

    # ------------------------------------------------------------------ #
    def save(self, path) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "TransformerClassifier":
        ckpt = torch.load(path, map_location=map_location)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model
