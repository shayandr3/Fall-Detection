import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from database.models import Base, AlertConfig

# Read DATABASE_URL from environment variable
# If not set → use SQLite automatically
# This single line handles both local and Docker deployment:
#
# Local development:
#   DATABASE_URL not set → uses SQLite file automatically
#   No setup needed
#
# Docker deployment:
#   DATABASE_URL=postgresql://admin:secret@postgres:5432/fall_detection
#   Set in docker-compose.yml environment section
#   Switches to PostgreSQL automatically
#
# Nothing else in the codebase changes — SQLAlchemy handles both
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///fall_detection.db"
)

# create_engine builds the connection to whatever database URL points to
# check_same_thread=False → SQLite specific setting
# Allows camera thread and API thread to share the same connection
# Not needed for PostgreSQL but harmless to include via connect_args
connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args
)

# sessionmaker creates a factory for database sessions
# Think of session as one conversation with the database
# autocommit=False → we manually commit — prevents accidental writes
# autoflush=False  → don't sync until we explicitly say so
# bind=engine      → connects sessions to our database engine
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


def init_db():
    # create_all looks at all classes inheriting from Base
    # Creates their tables in the database if they don't exist
    # Safe to call multiple times — skips existing tables
    Base.metadata.create_all(bind=engine)

    # Create default AlertConfig if none exists
    # Ensures app always has configuration to read on startup
    db = SessionLocal()
    try:
        existing = db.query(AlertConfig).first()
        if not existing:
            default_config = AlertConfig()
            db.add(default_config)
            db.commit()
            print("Default alert config created")
    finally:
        db.close()

    print(f"Database initialized — using: {DATABASE_URL}")


def get_db():
    # Generator function for FastAPI dependency injection
    # FastAPI calls this for every API request needing database
    # Opens session → gives to endpoint → closes when done
    # finally block ensures session closes even if error occurs
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()