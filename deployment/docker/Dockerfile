# deployment/docker/Dockerfile
# Multi-stage build:
#   Stage 1 (builder): install all dependencies
#   Stage 2 (runtime): copy only what's needed → smaller final image
#
# Multi-stage rationale:
#   Build tools (gcc, cmake, etc.) needed to compile some Python packages
#   add ~2GB to the image. We don't need them at runtime.
#   Final runtime image is ~40% smaller.

# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime AS runtime

# Runtime system dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libgl1-mesa-glx curl \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy Python packages from builder
COPY --from=builder /opt/conda /opt/conda

WORKDIR /app
COPY . .

# Create directories for runtime artifacts
RUN mkdir -p \
    data/raw data/processed data/registry \
    models/registry/artifacts models/serving \
    monitoring/logs monitoring/alerts monitoring/drift_reports \
    runs/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Health check: poll /health endpoint every 30s
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000 9090

CMD ["uvicorn", "deployment.api.app:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
