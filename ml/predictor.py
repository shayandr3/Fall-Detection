"""
Unified predictor — the single inference interface used by the live app.

The detector should not care *which* model is active; it just wants
``predict(window) -> (is_fall, confidence)``. This class hides the differences:

* loads the fitted **scaler** (the same object saved during preprocessing) and
  applies it so live features are scaled exactly as in training;
* loads whichever artifact is requested — Random Forest (``.joblib``), GRU or
  Transformer (``.pt``);
* for the RF, aggregates the window with the same ``flatten_for_rf`` used in
  training; for the sequence models, runs a torch forward pass on CPU.

Switching models at runtime (e.g. from the API) is just constructing a new
:class:`Predictor` with a different ``model_name``.
"""

from __future__ import annotations

import numpy as np
import joblib

from core import constants as C
from core.sequence_builder import flatten_for_rf


class Predictor:
    def __init__(self, model_name: str = C.DEFAULT_ACTIVE_MODEL):
        if model_name not in C.MODEL_NAMES:
            raise ValueError(
                f"Unknown model '{model_name}'. Choose from {C.MODEL_NAMES}."
            )
        self.model_name = model_name
        self.scaler = self._load_scaler()
        self._torch_model = None  # lazily built for sequence models
        self.model = self._load_model()

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _load_scaler(self):
        if not C.SCALER_PATH.exists():
            raise FileNotFoundError(
                f"Scaler not found at {C.SCALER_PATH}. Download it from your "
                f"Kaggle run into artifacts/ before running inference."
            )
        return joblib.load(C.SCALER_PATH)

    def _load_model(self):
        if self.model_name == "random_forest":
            if not C.RF_MODEL_PATH.exists():
                raise FileNotFoundError(f"RF model not found at {C.RF_MODEL_PATH}.")
            return joblib.load(C.RF_MODEL_PATH)

        # Torch models — import lazily so the RF-only path needs no torch.
        import torch  # noqa: F401

        if self.model_name == "gru":
            from ml.gru_model import GRUClassifier
            if not C.GRU_MODEL_PATH.exists():
                raise FileNotFoundError(f"GRU model not found at {C.GRU_MODEL_PATH}.")
            self._torch_model = GRUClassifier.load(C.GRU_MODEL_PATH)
        else:  # transformer
            from ml.transformer_model import TransformerClassifier
            if not C.TRANSFORMER_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Transformer model not found at {C.TRANSFORMER_MODEL_PATH}."
                )
            self._torch_model = TransformerClassifier.load(C.TRANSFORMER_MODEL_PATH)
        self._torch_model.eval()
        return self._torch_model

    # ------------------------------------------------------------------ #
    # Scaling
    # ------------------------------------------------------------------ #
    def _scale_window(self, window: np.ndarray) -> np.ndarray:
        """Apply the fitted scaler to a (seq_len, FEATURE_DIM) window."""
        return self.scaler.transform(window).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(self, window: np.ndarray) -> tuple[bool, float]:
        """Predict on one feature window.

        ``window`` is the UNSCALED ``(seq_len, FEATURE_DIM)`` array straight from
        :meth:`core.sequence_builder.SequenceBuffer.as_window`. Returns
        ``(is_fall, confidence_pct)`` where confidence is 0-100.
        """
        scaled = self._scale_window(window)

        if self.model_name == "random_forest":
            row = flatten_for_rf(scaled).reshape(1, -1)
            prob = float(self.model.predict_proba(row)[0, C.LABEL_FALL])
        else:
            import torch
            with torch.no_grad():
                x = torch.from_numpy(scaled).unsqueeze(0)  # (1, L, F)
                logits = self._torch_model(x)
                prob = float(torch.softmax(logits, dim=1)[0, C.LABEL_FALL])

        confidence_pct = prob * 100.0
        is_fall = confidence_pct >= C.DEFAULT_CONFIDENCE_THRESHOLD
        return is_fall, confidence_pct

    def predict_proba(self, window: np.ndarray) -> float:
        """Return just the fall probability in percent (0-100)."""
        _, conf = self.predict(window)
        return conf
