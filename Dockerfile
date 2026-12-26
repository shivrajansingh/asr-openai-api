# syntax=docker/dockerfile:1

# ---- Builder stage: compile/download all Python wheels once ----
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip3 wheel --wheel-dir /build/wheels -r requirements.txt

# ---- Runtime stage: slim CUDA runtime with only the compiled wheels ----
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime

LABEL org.opencontainers.image.title="ASR OpenAI API" \
      org.opencontainers.image.description="OpenAI-compatible FastAPI service for the Qwen3-ASR model family" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/src \
    HF_HOME=/app/models \
    MODEL_CACHE_PATH=/app/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY requirements.txt ./
COPY --from=builder /build/wheels /wheels
RUN pip3 install --no-index --find-links=/wheels -r requirements.txt && rm -rf /wheels

COPY --chown=appuser:appuser qwen_asr /app/qwen_asr
COPY --chown=appuser:appuser src /app/src
RUN mkdir -p /app/models && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# A single worker is required: the model lives in process memory on the GPU.
CMD ["uvicorn", "asr_openai_api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
