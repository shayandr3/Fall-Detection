"""
Pydantic schemas — the API's request/response contracts.

Separating these from the SQLAlchemy ORM models keeps the wire format stable and
decoupled from the database layer. ``from_attributes = True`` lets FastAPI build
a response straight from an ORM object.
"""

from __future__ import annotations

import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

# Our fields are named ``model_used`` / ``active_model``; Pydantic v2 reserves the
# ``model_`` prefix and warns. We don't use protected attributes, so opt out.
_ALLOW_MODEL_PREFIX = ConfigDict(protected_namespaces=())


# --------------------------------------------------------------------------- #
# Incidents
# --------------------------------------------------------------------------- #
class IncidentBase(BaseModel):
    model_config = _ALLOW_MODEL_PREFIX

    confidence: float = Field(..., ge=0, le=100)
    duration: float = 0.0
    fall_type: str = "unknown"
    model_used: str = "random_forest"


class IncidentCreate(IncidentBase):
    session_id: int


class IncidentOut(IncidentBase):
    model_config = ConfigDict(protected_namespaces=(), from_attributes=True)

    id: int
    timestamp: datetime.datetime
    date: str
    session_id: int


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
class SessionOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), from_attributes=True)

    id: int
    started_at: datetime.datetime
    ended_at: Optional[datetime.datetime] = None
    total_incidents: int
    avg_confidence: float
    status: str
    model_used: str


# --------------------------------------------------------------------------- #
# Alert config
# --------------------------------------------------------------------------- #
class AlertConfigOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), from_attributes=True)

    id: int
    consecutive_frames: int
    confidence_threshold: float
    alert_cooldown: int
    audio_enabled: int
    active_model: str
    updated_at: datetime.datetime


class AlertConfigUpdate(BaseModel):
    """All fields optional — patch only what you send."""
    model_config = _ALLOW_MODEL_PREFIX

    consecutive_frames: Optional[int] = Field(None, ge=1, le=120)
    confidence_threshold: Optional[float] = Field(None, ge=0, le=100)
    alert_cooldown: Optional[int] = Field(None, ge=0, le=3600)
    audio_enabled: Optional[int] = Field(None, ge=0, le=1)
    active_model: Optional[str] = None


# --------------------------------------------------------------------------- #
# Analytics
# --------------------------------------------------------------------------- #
class DailyCount(BaseModel):
    date: str
    count: int


class AnalyticsSummary(BaseModel):
    total_incidents: int
    total_sessions: int
    avg_confidence: float
    incidents_today: int
    busiest_date: Optional[str] = None
    per_model: dict[str, int]
