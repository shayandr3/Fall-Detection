"""
Live fall-detection monitor — application entrypoint.

Wires together every piece: camera -> pose estimator -> fall detector ->
alert manager, with a live HUD and database logging of sessions and incidents.

Typical use (after you've downloaded the trained artifacts from Kaggle into
``artifacts/``):

    python main.py                         # webcam 0, default (random_forest)
    python main.py --model gru             # use the GRU instead
    python main.py --source clip.mp4       # replay a video file
    python main.py --no-display --no-audio # headless

The DB-backed config (AlertConfig) seeds thresholds at startup; the API can
change those rows while this runs, and the loop re-reads them periodically.
"""

from __future__ import annotations

import argparse
import datetime
import time

from core import constants as C


def parse_args():
    p = argparse.ArgumentParser(description="Live fall-detection monitor")
    p.add_argument("--model", default=None, choices=C.MODEL_NAMES,
                   help="Which trained model to use (default: from AlertConfig).")
    p.add_argument("--source", default=0,
                   help="Camera index (int) or video file path. Default 0.")
    p.add_argument("--no-display", action="store_true", help="Run headless.")
    p.add_argument("--no-audio", action="store_true", help="Disable audio alerts.")
    return p.parse_args()


def _coerce_source(source):
    """'0' -> 0 (webcam index); leave file paths as strings."""
    try:
        return int(source)
    except (TypeError, ValueError):
        return source


def main():
    args = parse_args()

    # Imports kept inside main so `--help` works without cv2/torch installed.
    from app.camera import Camera
    from app.display import Display
    from core.pose_estimator import PoseEstimator
    from core.fall_detector import FallDetector
    from alert.alert_manager import AlertManager
    from database.db import init_db, SessionLocal
    from database.models import Session as DBSession, FallIncident, AlertConfig

    # --- database + config ---
    init_db()
    db = SessionLocal()
    config = db.query(AlertConfig).first()
    model_name = args.model or config.active_model
    print(f"Active model: {model_name}")

    # --- pipeline components ---
    pose = PoseEstimator()
    detector = FallDetector(
        model_name=model_name,
        confidence_threshold=config.confidence_threshold,
        consecutive_frames=config.consecutive_frames,
    )
    alert = AlertManager(
        cooldown_seconds=config.alert_cooldown,
        audio_enabled=bool(config.audio_enabled) and not args.no_audio,
    )
    display = None if args.no_display else Display(model_name=model_name)

    # --- open a monitoring session row ---
    session = DBSession(status="active", model_used=model_name)
    db.add(session)
    db.commit()
    db.refresh(session)
    print(f"Started session #{session.id}")

    camera = Camera(_coerce_source(args.source))
    incident_confidences: list[float] = []
    fall_start_time: float | None = None
    prev_t = time.monotonic()

    try:
        for frame in camera.frames():
            keypoints = pose.estimate(frame)
            result = detector.process_keypoints(keypoints)

            # Track a fall's duration from first fall-frame of a streak.
            if result.is_fall_frame and fall_start_time is None:
                fall_start_time = time.monotonic()
            elif not result.is_fall_frame:
                fall_start_time = None

            if result.fall_confirmed:
                duration = (time.monotonic() - fall_start_time) if fall_start_time else 0.0
                fired = alert.trigger(result.confidence)
                _log_incident(db, session, result.confidence, duration, model_name)
                incident_confidences.append(result.confidence)
                if fired:
                    print(f"Incident logged (conf {result.confidence:.1f}%, "
                          f"{duration:.1f}s)")

            # --- HUD ---
            if display is not None:
                now = time.monotonic()
                fps = 1.0 / max(now - prev_t, 1e-6)
                prev_t = now
                frame = pose.draw(frame)
                frame = display.render(frame, result, fps=fps,
                                       alert_active=result.fall_confirmed)
                if not display.show(frame):
                    break
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        _close_session(db, session, incident_confidences)
        camera.release()
        pose.close()
        if display is not None:
            display.close()
        db.close()
        print("Shut down cleanly.")


def _log_incident(db, session, confidence, duration, model_name):
    """Persist one confirmed fall and bump the session counter."""
    from database.models import FallIncident

    incident = FallIncident(
        date=datetime.date.today().isoformat(),
        confidence=confidence,
        duration=duration,
        fall_type="unknown",
        model_used=model_name,
        session_id=session.id,
    )
    db.add(incident)
    session.total_incidents = (session.total_incidents or 0) + 1
    db.commit()


def _close_session(db, session, confidences):
    """Mark the session completed and store summary stats."""
    session.ended_at = datetime.datetime.utcnow()
    session.status = "completed"
    if confidences:
        session.avg_confidence = sum(confidences) / len(confidences)
    db.commit()
    print(f"Closed session #{session.id} — {session.total_incidents} incident(s).")


if __name__ == "__main__":
    main()
