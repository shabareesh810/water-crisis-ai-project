# ══════════════════════════════════════════════════════
# Water Crisis AI – Dockerfile
# Multi-stage build for production FastAPI server
# ══════════════════════════════════════════════════════

# ── Stage 1: Builder ───────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ───────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="AIML Team, Sphoorthy Engineering College"
LABEL project="Water Crisis AI"
LABEL version="1.0.0"

WORKDIR /app

# Runtime system deps (libgomp for Random Forest parallelism)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl && \
    rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application files
COPY app.py          ./app.py
COPY train.py        ./train.py
COPY dataset/        ./dataset/
COPY ml_model/       ./ml_model/
COPY reports/        ./reports/

# Create non-root user (security best practice)
RUN useradd -m -u 1000 waterai && \
    chown -R waterai:waterai /app
USER waterai

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Entrypoint
CMD ["python", "-m", "uvicorn", "app:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "2", "--access-log"]
