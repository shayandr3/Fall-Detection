# Fall Detection System

Real-time human **fall detection** from a webcam, built for elderly-care /
patient monitoring. A pose estimator turns each video frame into body keypoints;
a model classifies short windows of motion as *fall* or *no-fall*; a confirmed
fall raises an audible alert and is logged to a database that a REST API exposes
for dashboards and analytics.

Three models are supported and benchmarked against each other: a **Random
Forest** baseline, a **GRU**, and a **Transformer**. Training is done on
**Kaggle** (GPU); inference runs on a CPU laptop.

---

## How it works (pipeline)

```
 webcam frame
     │
     ▼
 PoseEstimator        MediaPipe Pose → 17 COCO keypoints  (core/pose_estimator.py)
     │
     ▼
 FeatureExtractor     17 kp → 59-D feature vector          (core/feature_extractor.py)
     │                (translation+scale invariant + engineered fall cues)
     ▼
 SequenceBuffer       ring buffer of the last 30 frames    (core/sequence_builder.py)
     │
     ▼
 Predictor            scaler + RF / GRU / Transformer       (ml/predictor.py)
     │                → fall confidence %
     ▼
 FallDetector         debounce: N consecutive fall frames   (core/fall_detector.py)
     │                → confirmed fall
     ▼
 AlertManager + DB    audio alarm (cooldown) + log incident (alert/, database/)
```

**The key design principle:** the feature/scaler pipeline is *shared* between
training and inference. `core/feature_extractor.py` runs identically on Kaggle
and on the laptop, and the `StandardScaler` fit during preprocessing is saved and
shipped alongside the model. This guarantees the model sees the same feature
distribution in production as in training.

---

## Project layout

| Path | What it does |
|------|--------------|
| `core/constants.py` | Single source of truth: keypoint order, shapes, thresholds, paths |
| `core/feature_extractor.py` | Per-frame keypoints → 59-D feature vector (shared train/infer) |
| `core/sequence_builder.py` | Windowing (training) + live ring buffer + RF aggregation |
| `core/pose_estimator.py` | MediaPipe → COCO-17 keypoints (live only) |
| `core/fall_detector.py` | Per-frame orchestration + consecutive-frame debounce |
| `data/preprocessor.py` | Raw CSVs → windows + fitted scaler → `dataset.npz` |
| `data/augmentor.py` | Jitter / scale / flip / time-warp augmentation |
| `ml/gru_model.py`, `ml/transformer_model.py` | PyTorch architectures |
| `ml/dataset.py` | Dataset + class-balanced loaders |
| `ml/trainer_rf.py`, `trainer_gru.py`, `trainer_transformer.py` | Training + MLflow logging |
| `ml/evaluator.py` | Shared metrics (fall recall is the headline number) |
| `ml/predictor.py` | Unified inference interface for all 3 models |
| `app/camera.py`, `app/display.py` | Webcam capture + HUD overlay |
| `alert/alert_manager.py` | Audio alarm with cooldown |
| `api/` | FastAPI service: incidents, sessions, alert config, analytics |
| `database/` | SQLAlchemy models + engine (SQLite locally, Postgres in Docker) |
| `notebooks/` | Kaggle EDA + training notebooks |
| `main.py` | Live monitor entrypoint |
| `tests/` | Unit + API tests (no trained model required) |

---

## Dataset

Long-format pose CSVs under `data/raw/{fall,no_fall}/`, one file per clip:

```
Frame,Keypoint,X,Y,Confidence
1,Nose,325.18,84.43,0.9947
1,Left Eye,331.74,79.28,0.9910
...
```

17 COCO keypoints per frame. Currently **535 fall** and **273 no_fall** clips.
The class imbalance is handled by augmenting the training split to balance, plus
class weighting in the models.

---

## Training on Kaggle

Your laptop can't train, so training lives in `notebooks/`:

1. **Package the repo + data** as a Kaggle Dataset (include `data/raw/`).
2. Open `notebooks/gru_training.ipynb` (and/or `transformer_training.ipynb`).
3. Set `REPO_ROOT` to where the dataset is mounted (e.g.
   `/kaggle/input/fall-detection-repo`).
4. Enable the **GPU** accelerator, then **Run All**. Each notebook:
   - preprocesses raw CSVs → `dataset.npz` + `scaler.joblib`,
   - trains the model(s) with early stopping, logging to MLflow,
   - prints test metrics and **bundles the artifacts into a `.zip`**.
5. **Download** the artifacts and drop them into your laptop's `artifacts/`:

   ```
   artifacts/
   ├── scaler.joblib        # REQUIRED — must match the model
   ├── random_forest.joblib
   ├── gru.pt
   ├── transformer.pt
   └── feature_meta.json
   ```

`transformer_training.ipynb` trains the Transformer **and** the Random Forest, so
running both notebooks produces all three models.

> You can also run any trainer as a script from the repo root:
> `python -m data.preprocessor && python -m ml.trainer_gru`

---

## Running locally

```bash
# 1. Install deps (a virtualenv 'fall_env' already exists in this repo)
pip install -r requirements.txt

# 2. Make sure artifacts/ contains scaler.joblib + your model (from Kaggle)

# 3. Live monitor (webcam 0, default Random Forest)
python main.py
python main.py --model gru            # use a different model
python main.py --source clip.mp4      # replay a video file
python main.py --no-display --no-audio  # headless

# 4. The REST API (separate process)
uvicorn api.main:app --reload --port 8000
# docs at http://localhost:8000/docs
```

Press **q** in the video window to quit. Sessions and incidents are written to
`fall_detection.db` (SQLite) by default.

---

## API endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/incidents` | List falls (filter by `date`, `session_id`; paginated) |
| `POST` | `/incidents` | Create an incident |
| `GET`/`DELETE` | `/incidents/{id}` | Fetch / delete one |
| `GET` | `/sessions`, `/sessions/{id}` | Monitoring sessions |
| `GET` | `/alerts/config` | Current detector/alert configuration |
| `PATCH` | `/alerts/config` | Live-tune threshold, frames, cooldown, audio, active model |
| `GET` | `/analytics/summary` | Totals, today's count, busiest day, per-model breakdown |
| `GET` | `/analytics/daily?days=30` | Daily incident time series |

The live monitor reads `AlertConfig` at startup, so changing it via the API
re-tunes the detector without code changes.

---

## Docker

The image runs the **API** (not the camera). With Postgres:

```bash
docker compose up --build      # API on :8000, Postgres on :5432
```

`DATABASE_URL` switches the app from SQLite to Postgres automatically — no code
changes.

---

## Tests

```bash
pytest -q
```

`test_feature_extractor` / `test_sequence_builder` / `test_fall_detector` /
`test_api` all run **without** trained artifacts (the detector test uses a fake
predictor; the API test uses an in-memory database).

---

## Configuration reference

Defaults live in `core/constants.py`; runtime values come from the DB
`AlertConfig` row:

| Setting | Default | Meaning |
|---------|---------|---------|
| `SEQUENCE_LENGTH` | 30 | Frames per window (~1.2–1.5 s) |
| `confidence_threshold` | 60.0 | % confidence for a frame to count as a fall |
| `consecutive_frames` | 10 | Consecutive fall frames before an alert fires |
| `alert_cooldown` | 30 | Seconds between repeated alerts |
| `MIN_KEYPOINT_CONFIDENCE` | 0.30 | Below this, a keypoint is imputed |
