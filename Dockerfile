# syntax=docker/dockerfile:1

FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv && \
    pip install --upgrade pip setuptools wheel

RUN pip install \
    torch==2.8.0 \
    torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && \
    pip install omnivoice==0.2.1 voicetut-tts==0.1.1 transformers==5.25.1

FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04 AS runtime

# USE_HUB_KERNELS=0: transformers 5.x fetches optimized layers (e.g.
# kernels-community/rotary) from the HF Hub by default. Offline workers can't,
# so model load crashed. Use the built-in PyTorch layers instead.
ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    USE_HUB_KERNELS=0 \
    PORT=8080 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    libsndfile1 \
    curl \
    gosu \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

COPY requirements-bootstrap.txt /tmp/requirements-bootstrap.txt
RUN pip install -r /tmp/requirements-bootstrap.txt

WORKDIR /app
COPY app/ /app/app/
COPY api/ /app/api/
COPY scripts/ /app/scripts/
COPY handler.py /app/handler.py
COPY entrypoint.sh /entrypoint.sh

RUN useradd -m -u 1000 appuser && \
    mkdir -p /data/omnivoice-model && \
    chown -R appuser:appuser /app /data/omnivoice-model && \
    chmod +x /entrypoint.sh

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f "http://localhost:${PORT}/healthz" || exit 1

ENTRYPOINT ["/entrypoint.sh"]
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]

# ---------------------------------------------------------------------------
# Serverless target — queue worker for RunPod on-demand endpoints.
# Build: docker build --platform linux/amd64 --target serverless \
#          -t <registry>/omnivoice-serverless:latest .
# Runs as non-root (appuser via entrypoint).
# Model weights (~3.3 GB) are BAKED INTO THE IMAGE at /models/voicetut, so workers
# no longer read them from a Network Volume on every cold start (faster boot,
# less billed startup time, no lock-in to one datacenter). Detach the volume.
# ---------------------------------------------------------------------------
FROM runtime AS serverless

ARG MODEL_NAME=mohammedaly22/VoiceTut-TTS

# Download weights at build time (online only for this step), then make them
# readable by appuser so the entrypoint never needs to chmod/chown at runtime.
RUN mkdir -p /models/voicetut && \
    MODEL_STORE_DIR=/models/voicetut MODEL_NAME=${MODEL_NAME} \
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 \
    python /app/scripts/bootstrap_model.py && \
    chown -R appuser:appuser /models && \
    chmod -R a+rX /models

ENV MODEL_STORE_DIR=/models/voicetut \
    DEVICE=cuda:0 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    SKIP_RECURSIVE_CHOWN=1 \
    SKIP_STORE_PERMS=1 \
    MAX_CONCURRENT_REQUESTS=1 \
    MAX_QUEUE_SIZE=8 \
    REQUEST_TIMEOUT=120 \
    LOG_LEVEL=INFO \
    OUTPUT_FORMAT=wav \
    SPEECH_PROVIDER=voicetut \
    DEFAULT_SPEAKER=Mohammed \
    DEFAULT_NUM_STEP=16 \
    WARMUP_TEXT="ازيك عامل ايه؟" \
    MODEL_NAME=${MODEL_NAME} \
    READY_MARKER_PATH=/tmp/omnivoice-ready \
    BOOTSTRAP_IF_EMPTY=0

# Ready after SpeechEngine warmup writes READY_MARKER_PATH (no FastAPI port).
HEALTHCHECK --interval=30s --timeout=10s --start-period=300s --retries=3 \
    CMD test -f /tmp/omnivoice-ready || exit 1

ENTRYPOINT ["/entrypoint.sh"]
CMD ["python", "-u", "/app/handler.py"]

# Default image for `docker build` / RunPod GitHub integration (no --target).
# MUST be serverless — otherwise the image runs uvicorn and queue jobs never start.
FROM serverless
