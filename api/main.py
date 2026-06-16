"""
FastAPI application factory.

Mounts the incident, session, alert-config, and analytics routers, initialises
the database on startup, and exposes a health check. Run with:

    uvicorn api.main:app --reload --port 8000

Interactive docs at  http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from database.db import init_db
from api.routes import incidents, alerts, analytics


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure tables + default AlertConfig exist before serving traffic.
    init_db()
    yield


app = FastAPI(
    title="Fall Detection API",
    description="Incidents, sessions, alert configuration, and analytics for "
                "the real-time fall-detection system.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(incidents.router)
app.include_router(incidents.sessions_router)
app.include_router(alerts.router)
app.include_router(analytics.router)


@app.get("/", tags=["health"])
def root():
    return {"service": "fall-detection-api", "status": "ok"}


@app.get("/health", tags=["health"])
def health():
    return {"status": "healthy"}
