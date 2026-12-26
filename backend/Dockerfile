# syntax=docker/dockerfile:1

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence_transformers \
    UPLOAD_TEMP_DIR=/app/uploads \
    APP_PORT=8000

WORKDIR /app

# Minimal runtime system library required by PyTorch CPU / OpenMP wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged runtime user and writable cache/temp directories
RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --home-dir /app --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/uploads /app/.cache/huggingface /app/.cache/sentence_transformers \
    && chown -R appuser:appgroup /app

COPY requirements.txt ./

# Install CPU-only PyTorch first to avoid downloading multi-GB CUDA wheels,
# then install the remaining backend dependencies from requirements.txt.
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3.0" \
    && pip install -r requirements.txt

# Copy backend application source (tests, .env, caches excluded via .dockerignore)
COPY --chown=appuser:appgroup app ./app

# Optional: pass --build-arg PRELOAD_EMBEDDING_MODEL=true for zero cold-start
# embedding downloads in immutable production images (e.g., AWS ECR / ECS Fargate).
ARG PRELOAD_EMBEDDING_MODEL=false
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN if [ "$PRELOAD_EMBEDDING_MODEL" = "true" ]; then \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}', device='cpu')" \
      && chown -R appuser:appgroup /app/.cache; \
    fi

USER appuser

EXPOSE 8000

# Root liveness probe (does not hit Supabase or external LLM providers)
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

# Single worker preserves in-process embedding cache, cooldown state, and rate-limiter consistency.
# Scale horizontally via container replicas (e.g., ECS Fargate tasks) behind a load balancer.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
