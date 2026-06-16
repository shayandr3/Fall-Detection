"""
Analytics endpoints — aggregate views over logged incidents/sessions.

These power a dashboard: overall counts, today's tally, the busiest day, a
per-model breakdown, and a daily time series for charting.
"""

from __future__ import annotations

import datetime

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.db import get_db
from database.models import FallIncident, Session as DBSession
from api.schemas import AnalyticsSummary, DailyCount

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/summary", response_model=AnalyticsSummary)
def summary(db: Session = Depends(get_db)):
    """Headline numbers for the dashboard."""
    total_incidents = db.query(func.count(FallIncident.id)).scalar() or 0
    total_sessions = db.query(func.count(DBSession.id)).scalar() or 0
    avg_conf = db.query(func.avg(FallIncident.confidence)).scalar() or 0.0

    today = datetime.date.today().isoformat()
    incidents_today = (
        db.query(func.count(FallIncident.id))
        .filter(FallIncident.date == today)
        .scalar()
        or 0
    )

    # Busiest day = date with the most incidents.
    busiest = (
        db.query(FallIncident.date, func.count(FallIncident.id).label("n"))
        .group_by(FallIncident.date)
        .order_by(func.count(FallIncident.id).desc())
        .first()
    )
    busiest_date = busiest[0] if busiest else None

    # Per-model breakdown.
    per_model_rows = (
        db.query(FallIncident.model_used, func.count(FallIncident.id))
        .group_by(FallIncident.model_used)
        .all()
    )
    per_model = {model: count for model, count in per_model_rows}

    return AnalyticsSummary(
        total_incidents=total_incidents,
        total_sessions=total_sessions,
        avg_confidence=round(float(avg_conf), 2),
        incidents_today=incidents_today,
        busiest_date=busiest_date,
        per_model=per_model,
    )


@router.get("/daily", response_model=list[DailyCount])
def daily(
    db: Session = Depends(get_db),
    days: int = Query(30, ge=1, le=365, description="How many recent days."),
):
    """Per-day incident counts, oldest first, for a time-series chart."""
    rows = (
        db.query(FallIncident.date, func.count(FallIncident.id))
        .group_by(FallIncident.date)
        .order_by(FallIncident.date.desc())
        .limit(days)
        .all()
    )
    # Returned desc from the DB; present ascending for charting.
    return [DailyCount(date=d, count=c) for d, c in reversed(rows)]
