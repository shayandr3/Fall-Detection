"""
Preprocessing — raw keypoint CSVs  ->  model-ready tensors + fitted scaler.

This is the FIRST thing you run on Kaggle (the training notebooks call
:func:`build_dataset`). It does the heavy, deterministic data work once so the
three trainers can all consume the same prepared arrays:

  1. Read every long-format CSV in ``data/raw/{fall,no_fall}/``.
  2. Pivot each clip from long form (one row per keypoint) to a dense
     ``(T, 17, 3)`` array in canonical COCO-17 order.
  3. Split CLIPS (not windows) into train/val/test — splitting per-clip is what
     prevents windows from the same clip leaking across splits.
  4. Augment the training clips to balance the classes.
  5. Slide windows -> per-frame features -> ``(N, SEQUENCE_LENGTH, FEATURE_DIM)``.
  6. Fit a StandardScaler on the TRAIN features only, save it, and apply it to
     all splits. The saved scaler is later shipped to the laptop so live
     inference scales features identically.
  7. Save everything to ``data/processed/dataset.npz``.

Run from the project root:  ``python -m data.preprocessor``
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

from core import constants as C
from core.feature_extractor import extract_sequence_features
from core.sequence_builder import windows_from_clip
from data.augmentor import augment_clip


# --------------------------------------------------------------------------- #
# CSV loading
# --------------------------------------------------------------------------- #
def load_clip_csv(path) -> np.ndarray:
    """Load one long-format CSV into a dense ``(T, 17, 3)`` array.

    The CSV has columns ``Frame, Keypoint, X, Y, Confidence`` with 17 rows per
    frame. We pivot so that, for every frame, keypoints are ordered exactly as
    ``KEYPOINT_NAMES``. Missing keypoints (should not happen, but guard anyway)
    are filled with zeros / zero-confidence.
    """
    df = pd.read_csv(path)

    # Map keypoint name -> canonical index; drop anything unexpected.
    df = df[df["Keypoint"].isin(C.KP)]
    df["kp_idx"] = df["Keypoint"].map(C.KP)

    frames = sorted(df["Frame"].unique())
    frame_to_pos = {f: i for i, f in enumerate(frames)}
    T = len(frames)

    clip = np.zeros((T, C.NUM_KEYPOINTS, 3), dtype=np.float32)
    rows = df[["Frame", "kp_idx", "X", "Y", "Confidence"]].to_numpy()
    for frame, kp_idx, x, y, conf in rows:
        clip[frame_to_pos[int(frame)], int(kp_idx)] = (x, y, conf)
    return clip


def discover_clips() -> list[tuple[object, int]]:
    """Return ``[(csv_path, label), ...]`` for every raw clip found."""
    items: list[tuple[object, int]] = []
    for class_name, label in C.CLASS_TO_LABEL.items():
        class_dir = C.RAW_DIR / class_name
        if not class_dir.exists():
            continue
        for csv_path in sorted(class_dir.glob("*.csv")):
            items.append((csv_path, label))
    return items


# --------------------------------------------------------------------------- #
# Split helpers (per-clip, stratified, reproducible)
# --------------------------------------------------------------------------- #
def _split_indices(labels: np.ndarray, rng: np.random.Generator):
    """Stratified per-clip split into (train, val, test) index arrays."""
    train_idx, val_idx, test_idx = [], [], []
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * C.TEST_FRACTION))
        n_val = int(round(n * C.VAL_FRACTION))
        test_idx.extend(idx[:n_test])
        val_idx.extend(idx[n_test : n_test + n_val])
        train_idx.extend(idx[n_test + n_val :])
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


# --------------------------------------------------------------------------- #
# Window/feature generation
# --------------------------------------------------------------------------- #
def _clips_to_windows(clips: list[np.ndarray], labels: list[int]):
    """Feature-extract + window a list of raw clips.

    Returns ``(X, y)`` where X is ``(N, SEQUENCE_LENGTH, FEATURE_DIM)``.
    """
    X_list, y_list = [], []
    for clip, label in zip(clips, labels):
        feats = extract_sequence_features(clip)        # (T, FEATURE_DIM)
        windows = windows_from_clip(feats)             # (n, L, FEATURE_DIM)
        X_list.append(windows)
        y_list.append(np.full(len(windows), label, dtype=np.int64))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    return X, y


def _balance_with_augmentation(clips, labels, rng):
    """Augment minority-class CLIPS until classes are roughly balanced.

    Returns extended (clips, labels) lists. Only call this on the TRAIN split.
    """
    labels_arr = np.array(labels)
    counts = {lbl: int((labels_arr == lbl).sum()) for lbl in np.unique(labels_arr)}
    target = max(counts.values())

    extra_clips, extra_labels = [], []
    for lbl, count in counts.items():
        if count >= target:
            continue
        minority = [c for c, l in zip(clips, labels) if l == lbl]
        needed = target - count
        for i in range(needed):
            base = minority[i % len(minority)]
            extra_clips.append(augment_clip(base, rng))
            extra_labels.append(int(lbl))

    return clips + extra_clips, labels + extra_labels


# --------------------------------------------------------------------------- #
# Scaling
# --------------------------------------------------------------------------- #
def _fit_scaler(X_train: np.ndarray) -> StandardScaler:
    """Fit a StandardScaler on flattened train frames and return it."""
    scaler = StandardScaler()
    flat = X_train.reshape(-1, C.FEATURE_DIM)
    scaler.fit(flat)
    return scaler


def _apply_scaler(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Scale every frame of every window, preserving shape."""
    n, L, F = X.shape
    flat = scaler.transform(X.reshape(-1, F))
    return flat.reshape(n, L, F).astype(np.float32)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_dataset(save: bool = True, augment: bool = True) -> dict:
    """Run the full preprocessing pipeline and (optionally) save artifacts.

    Returns a dict with the train/val/test tensors and the fitted scaler.
    """
    rng = np.random.default_rng(C.RANDOM_SEED)

    items = discover_clips()
    if not items:
        raise FileNotFoundError(
            f"No CSVs found under {C.RAW_DIR}. Expected data/raw/fall and "
            f"data/raw/no_fall."
        )
    print(f"Found {len(items)} clips.")

    # Load all clips up front (keypoint arrays are small).
    clips, labels = [], []
    for path, label in items:
        clips.append(load_clip_csv(path))
        labels.append(label)
    labels_arr = np.array(labels)

    # --- per-clip split (no window leakage across splits) ---
    train_i, val_i, test_i = _split_indices(labels_arr, rng)
    print(f"Clips -> train {len(train_i)}  val {len(val_i)}  test {len(test_i)}")

    train_clips = [clips[i] for i in train_i]
    train_labels = [labels[i] for i in train_i]
    val_clips = [clips[i] for i in val_i]
    val_labels = [labels[i] for i in val_i]
    test_clips = [clips[i] for i in test_i]
    test_labels = [labels[i] for i in test_i]

    # --- balance the training set with augmentation ---
    if augment:
        train_clips, train_labels = _balance_with_augmentation(
            train_clips, train_labels, rng
        )
        print(f"After augmentation: {len(train_clips)} train clips")

    # --- windows + features ---
    X_train, y_train = _clips_to_windows(train_clips, train_labels)
    X_val, y_val = _clips_to_windows(val_clips, val_labels)
    X_test, y_test = _clips_to_windows(test_clips, test_labels)
    print(
        f"Windows -> train {X_train.shape}  val {X_val.shape}  test {X_test.shape}"
    )

    # --- scaler fit on TRAIN only, applied to all splits ---
    scaler = _fit_scaler(X_train)
    X_train = _apply_scaler(X_train, scaler)
    X_val = _apply_scaler(X_val, scaler)
    X_test = _apply_scaler(X_test, scaler)

    result = {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "scaler": scaler,
    }

    if save:
        C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            C.PROCESSED_DIR / "dataset.npz",
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            X_test=X_test, y_test=y_test,
        )
        joblib.dump(scaler, C.SCALER_PATH)
        with open(C.META_PATH, "w") as f:
            json.dump(
                {
                    "feature_dim": C.FEATURE_DIM,
                    "sequence_length": C.SEQUENCE_LENGTH,
                    "num_keypoints": C.NUM_KEYPOINTS,
                    "class_names": C.CLASS_NAMES,
                },
                f,
                indent=2,
            )
        print(f"Saved dataset -> {C.PROCESSED_DIR / 'dataset.npz'}")
        print(f"Saved scaler  -> {C.SCALER_PATH}")

    return result


def load_processed() -> dict:
    """Load the saved ``dataset.npz`` (used by trainers)."""
    path = C.PROCESSED_DIR / "dataset.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m data.preprocessor` first."
        )
    data = np.load(path)
    return {k: data[k] for k in data.files}


if __name__ == "__main__":
    build_dataset(save=True, augment=True)
