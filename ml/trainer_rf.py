"""
Random Forest trainer.

The RF is the lightweight baseline and the default live model — it needs no GPU,
trains in seconds, and predicts in microseconds on the laptop. It cannot read a
raw sequence, so each window is collapsed into a single aggregated feature row by
:func:`core.sequence_builder.flatten_batch_for_rf` (mean/std/min/max/last over
time).

Run on Kaggle (or locally) from the project root:
    python -m ml.trainer_rf
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import mlflow

from core import constants as C
from core.sequence_builder import flatten_batch_for_rf
from data.preprocessor import load_processed
from ml.evaluator import evaluate, pretty_print, metrics_for_mlflow


def train_rf(
    data: dict | None = None,
    n_estimators: int = 300,
    max_depth: int | None = None,
    log_mlflow: bool = True,
) -> tuple[RandomForestClassifier, dict]:
    """Train + evaluate the Random Forest, save it, return (model, test_metrics)."""
    if data is None:
        data = load_processed()

    # Collapse sequences -> tabular rows.
    X_train = flatten_batch_for_rf(data["X_train"])
    X_val = flatten_batch_for_rf(data["X_val"])
    X_test = flatten_batch_for_rf(data["X_test"])
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced",          # extra guard against imbalance
        n_jobs=-1,
        random_state=C.RANDOM_SEED,
    )

    def _fit_and_eval():
        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, C.LABEL_FALL]
        val_metrics = evaluate(y_val, model.predict(X_val), val_prob)
        pretty_print(val_metrics, "Random Forest — validation")

        test_prob = model.predict_proba(X_test)[:, C.LABEL_FALL]
        test_metrics = evaluate(y_test, model.predict(X_test), test_prob)
        pretty_print(test_metrics, "Random Forest — test")
        return val_metrics, test_metrics

    if log_mlflow:
        mlflow.set_experiment("fall_detection")
        with mlflow.start_run(run_name="random_forest"):
            mlflow.log_params(
                {"model": "random_forest", "n_estimators": n_estimators,
                 "max_depth": max_depth, "rf_feature_dim": X_train.shape[1]}
            )
            val_metrics, test_metrics = _fit_and_eval()
            mlflow.log_metrics(
                {f"val_{k}": v for k, v in metrics_for_mlflow(val_metrics).items()}
            )
            mlflow.log_metrics(
                {f"test_{k}": v for k, v in metrics_for_mlflow(test_metrics).items()}
            )
            mlflow.sklearn.log_model(model, "model")
    else:
        _, test_metrics = _fit_and_eval()

    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, C.RF_MODEL_PATH)
    print(f"Saved RF -> {C.RF_MODEL_PATH}")
    return model, test_metrics


if __name__ == "__main__":
    train_rf()
