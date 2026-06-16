# Fall-detection API image.
#
# This image runs the *FastAPI service* (incidents / analytics / alert config),
# NOT the live camera monitor — webcams and GUI windows don't belong in a
# container. Training happens on Kaggle; only the trained artifacts in
# artifacts/ are needed for any inference the API might do.

FROM python:3.11-slim

# System libs OpenCV/MediaPipe link against, even in headless use.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install deps first so Docker caches them across code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code.
COPY . .

EXPOSE 8000

# Serve the API. DATABASE_URL (see docker-compose) switches SQLite -> Postgres.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
