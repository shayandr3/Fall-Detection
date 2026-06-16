"""
Incident & session endpoints.

Read access to logged falls (with simple filtering/pagination) plus a create
endpoint so other processes could push incidents over HTTP if desired.
"""

from __future__ import annotations

from typing import Optional

import datetime
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from database.db import get_db
from database.models import FallIncident, Session as DBSession
from api.schemas import IncidentOut, IncidentCreate, SessionOut

router = APIRouter(prefix="/incidents", tags=["incidents"])


@router.get("", response_model=list[IncidentOut])
def list_incidents(
    db: Session = Depends(get_db),
    date: Optional[str] = Query(None, description="Filter by YYYY-MM-DD."),
    session_id: Optional[int] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """List incidents, newest first, with optional filters."""
    q = db.query(FallIncident)
    if date:
        q = q.filter(FallIncident.date == date)
    if session_id is not None:
        q = q.filter(FallIncident.session_id == session_id)
    return (
        q.order_by(FallIncident.timestamp.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get("/{incident_id}", response_model=IncidentOut)
def get_incident(incident_id: int, db: Session = Depends(get_db)):
    incident = db.get(FallIncident, incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@router.post("", response_model=IncidentOut, status_code=201)
def create_incident(payload: IncidentCreate, db: Session = Depends(get_db)):
    """Create an incident (also bumps the parent session's counter)."""
    session = db.get(DBSession, payload.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session_id does not exist")

    incident = FallIncident(
        date=datetime.date.today().isoformat(),
        confidence=payload.confidence,
        duration=payload.duration,
        fall_type=payload.fall_type,
        model_used=payload.model_used,
        session_id=payload.session_id,
    )
    db.add(incident)
    session.total_incidents = (session.total_incidents or 0) + 1
    db.commit()
    db.refresh(incident)
    return incident


@router.delete("/{incident_id}", status_code=204)
def delete_incident(incident_id: int, db: Session = Depends(get_db)):
    incident = db.get(FallIncident, incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    db.delete(incident)
    db.commit()


# --- sessions (read-only) live alongside incidents ---
sessions_router = APIRouter(prefix="/sessions", tags=["sessions"])


@sessions_router.get("", response_model=list[SessionOut])
def list_sessions(
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    return (
        db.query(DBSession)
        .order_by(DBSession.started_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@sessions_router.get("/{session_id}", response_model=SessionOut)
def get_session(session_id: int, db: Session = Depends(get_db)):
    session = db.get(DBSession, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session
