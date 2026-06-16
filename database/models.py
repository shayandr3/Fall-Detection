from sqlalchemy import (
    Column, Integer, String,
    DateTime, Float, ForeignKey
)
from sqlalchemy.orm import declarative_base, relationship
import datetime

# Base is the registration system for all our tables
# Every class that inherits from Base becomes a database table
# When we call Base.metadata.create_all() → creates all tables at once
Base = declarative_base()


class FallIncident(Base):
    __tablename__ = "fall_incidents"

    # Primary key — unique ID for each incident
    # autoincrement=True → database assigns 1,2,3 automatically
    id         = Column(Integer, primary_key=True, autoincrement=True)

    # When the fall was detected
    timestamp  = Column(DateTime, default=datetime.datetime.utcnow)

    # Date string "2024-01-15" — stored separately for easy daily queries
    # Without this we'd have to parse timestamp every time we filter by date
    date       = Column(String, nullable=False)

    # How confident the model was — 0.0 to 100.0
    confidence = Column(Float, nullable=False)

    # How many seconds the fall event lasted
    duration   = Column(Float, default=0.0)

    # Type of fall detected
    # Values: "forward", "backward", "sideways", "unknown"
    fall_type  = Column(String, default="unknown")

    # Which model made this prediction
    # Values: "random_forest", "gru", "transformer"
    # Useful for comparing model performance in production
    model_used = Column(String, default="random_forest")

    # Foreign key — links every incident to a session
    # ForeignKey("sessions.id") → references id column in sessions table
    # Same as: FOREIGN KEY (session_id) REFERENCES sessions(id) in SQL
    # nullable=False → every incident MUST belong to a session
    session_id = Column(
        Integer,
        ForeignKey("sessions.id"),
        nullable=False
    )

    # relationship() → lets us access Session object directly
    # incident.session → gives full Session object without extra query
    # back_populates="incidents" → Session.incidents points back here
    session    = relationship("Session", back_populates="incidents")

    def __repr__(self):
        return (
            f"<FallIncident("
            f"id={self.id}, "
            f"confidence={self.confidence}, "
            f"type={self.fall_type})>"
        )


class Session(Base):
    __tablename__ = "sessions"

    id               = Column(Integer, primary_key=True, autoincrement=True)

    # Session timing
    started_at       = Column(DateTime, default=datetime.datetime.utcnow)
    ended_at         = Column(DateTime, nullable=True)

    # Session statistics — updated as incidents occur
    total_incidents  = Column(Integer, default=0)

    # Average confidence across all incidents in session
    avg_confidence   = Column(Float, default=0.0)

    # Session status
    # "active"    → currently running
    # "completed" → properly ended
    # "crashed"   → app closed without proper shutdown
    status           = Column(String, default="active")

    # Which model was used this session
    model_used       = Column(String, default="random_forest")

    # One session has many incidents
    # cascade="all, delete" → deleting session deletes all its incidents
    # This is same as ON DELETE CASCADE in raw SQL
    incidents        = relationship(
        "FallIncident",
        back_populates="session",
        cascade="all, delete"
    )

    def __repr__(self):
        return (
            f"<Session("
            f"id={self.id}, "
            f"status={self.status}, "
            f"incidents={self.total_incidents})>"
        )


class AlertConfig(Base):
    __tablename__ = "alert_configs"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # Consecutive frames threshold
    # How many consecutive fall-predicted frames before alert fires
    # At 20-25 FPS: 10 frames = ~0.4-0.5 seconds
    # Short enough to catch real falls, long enough to ignore glitches
    consecutive_frames = Column(Integer, default=10)

    # Minimum confidence percentage to count frame as fall
    # 60.0 means model must be 60%+ confident it's a fall
    # Higher = fewer false alarms but might miss real falls
    confidence_threshold = Column(Float, default=60.0)

    # Seconds between repeated alerts for same ongoing event
    # Prevents audio alarm spam when person stays on ground
    alert_cooldown = Column(Integer, default=30)

    # Whether audio alert is enabled
    # Stored as Integer because SQLite has no Boolean type
    # 1 = True (enabled), 0 = False (disabled)
    audio_enabled = Column(Integer, default=1)

    # Which model to use for real time inference
    # Can be changed via API without restarting app
    active_model = Column(String, default="random_forest")

    # When config was last changed — for audit trail
    updated_at = Column(DateTime, default=datetime.datetime.utcnow)

    def __repr__(self):
        return (
            f"<AlertConfig("
            f"frames={self.consecutive_frames}, "
            f"threshold={self.confidence_threshold}, "
            f"model={self.active_model})>"
        )