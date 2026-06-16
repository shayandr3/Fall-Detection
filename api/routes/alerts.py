"""
Alert-configuration endpoints.

Exposes the single :class:`AlertConfig` row so an operator (or a UI) can tune the
detector live — confidence threshold, consecutive-frame count, cooldown, audio
on/off, and which model is active — without restarting the monitor. The running
``main.py`` loop re-reads this row periodically and applies changes on the fly.
"""

from __future__ import annotations

import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from core import constants as C
from database.db import get_db
from database.models import AlertConfig
from api.schemas import AlertConfigOut, AlertConfigUpdate

router = APIRouter(prefix="/alerts/config", tags=["alerts"])


def _get_or_create(db: Session) -> AlertConfig:
    config = db.query(AlertConfig).first()
    if config is None:
        config = AlertConfig()
        db.add(config)
        db.commit()
        db.refresh(config)
    return config


@router.get("", response_model=AlertConfigOut)
def get_config(db: Session = Depends(get_db)):
    return _get_or_create(db)


@router.patch("", response_model=AlertConfigOut)
def update_config(payload: AlertConfigUpdate, db: Session = Depends(get_db)):
    config = _get_or_create(db)

    if payload.active_model is not None and payload.active_model not in C.MODEL_NAMES:
        raise HTTPException(
            status_code=422,
            detail=f"active_model must be one of {C.MODEL_NAMES}",
        )

    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(config, field, value)
    config.updated_at = datetime.datetime.utcnow()

    db.commit()
    db.refresh(config)
    return config
