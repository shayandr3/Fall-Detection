"""
Transformer trainer.

Same training/early-stopping/MLflow machinery as the GRU trainer but for
:class:`ml.transformer_model.TransformerClassifier`. Kept as a separate file so
each model can be launched independently from its own Kaggle notebook cell.

Run from the project root:
    python -m ml.trainer_transformer
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import mlflow

from core import constants as C
from data.preprocessor import load_processed
from ml.dataset import make_loaders
from ml.transformer_model import TransformerClassifier
from ml.evaluator import evaluate, pretty_print, metrics_for_mlflow


def _run_epoch(model, loader, criterion, optimizer, device, train: bool):
    """Run one epoch; return (mean_loss, y_true, y_pred, y_prob)."""
    model.train() if train else model.eval()
    losses, all_true, all_pred, all_prob = [], [], [], []

    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            prob = torch.softmax(logits, dim=1)[:, C.LABEL_FALL]
            losses.append(loss.item())
            all_true.append(yb.cpu().numpy())
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_prob.append(prob.detach().cpu().numpy())

    return (
        float(np.mean(losses)),
        np.concatenate(all_true),
        np.concatenate(all_pred),
        np.concatenate(all_prob),
    )


def train_transformer(
    data: dict | None = None,
    epochs: int = C.NUM_EPOCHS,
    lr: float = C.LEARNING_RATE,
    patience: int = 8,
    log_mlflow: bool = True,
) -> tuple[TransformerClassifier, dict]:
    """Train + evaluate the Transformer, save best checkpoint, return (model, metrics)."""
    if data is None:
        data = load_processed()

    torch.manual_seed(C.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Transformer on {device}")

    train_loader, val_loader, test_loader = make_loaders(data)
    model = TransformerClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    # Transformers like a slightly gentler LR; warmup via AdamW + plateau decay.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_f1, best_state, epochs_no_improve = -1.0, None, 0

    def _loop():
        nonlocal best_f1, best_state, epochs_no_improve
        for epoch in range(1, epochs + 1):
            tr_loss, *_ = _run_epoch(model, train_loader, criterion, optimizer, device, True)
            val_loss, vy, vp, vprob = _run_epoch(model, val_loader, criterion, optimizer, device, False)
            val_metrics = evaluate(vy, vp, vprob)
            scheduler.step(val_metrics["fall_f1"])

            print(
                f"epoch {epoch:02d}  train_loss {tr_loss:.4f}  "
                f"val_loss {val_loss:.4f}  val_fall_f1 {val_metrics['fall_f1']:.4f}  "
                f"val_fall_recall {val_metrics['fall_recall']:.4f}"
            )
            if log_mlflow:
                mlflow.log_metrics(
                    {"train_loss": tr_loss, "val_loss": val_loss,
                     "val_fall_f1": val_metrics["fall_f1"],
                     "val_fall_recall": val_metrics["fall_recall"]},
                    step=epoch,
                )

            if val_metrics["fall_f1"] > best_f1:
                best_f1 = val_metrics["fall_f1"]
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping at epoch {epoch} (best fall_f1 {best_f1:.4f})")
                    break

    if log_mlflow:
        mlflow.set_experiment("fall_detection")
        with mlflow.start_run(run_name="transformer"):
            mlflow.log_params({"model": "transformer", "epochs": epochs, "lr": lr, **model.config})
            _loop()
            if best_state is not None:
                model.load_state_dict(best_state)
            _, ty, tp, tprob = _run_epoch(model, test_loader, criterion, optimizer, device, False)
            test_metrics = evaluate(ty, tp, tprob)
            pretty_print(test_metrics, "Transformer — test")
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics_for_mlflow(test_metrics).items()})
    else:
        _loop()
        if best_state is not None:
            model.load_state_dict(best_state)
        _, ty, tp, tprob = _run_epoch(model, test_loader, criterion, optimizer, device, False)
        test_metrics = evaluate(ty, tp, tprob)
        pretty_print(test_metrics, "Transformer — test")

    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(C.TRANSFORMER_MODEL_PATH)
    print(f"Saved Transformer -> {C.TRANSFORMER_MODEL_PATH}")
    return model, test_metrics


if __name__ == "__main__":
    train_transformer()
