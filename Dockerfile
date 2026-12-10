# syntax=docker/dockerfile:1

# TensorFlow 2.20 ships wheels for Python 3.11-3.13 only.
ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.11.21

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# -----------------------
# Build stage: resolve and install dependencies into /app/.venv
# -----------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS build

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first, so editing source code doesn't re-download TensorFlow
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# Then the project itself. It stays an editable install on purpose:
# constants.py locates models/ relative to the source tree (/app).
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# -----------------------
# Runtime stage: same Python base, no uv, no build cache, non-root user
# -----------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    HOME=/tmp

RUN groupadd --system --gid 10001 catdog \
 && useradd --system --uid 10001 --gid catdog --no-create-home --shell /usr/sbin/nologin catdog

WORKDIR /app

# Owned by root and read-only to the app user; only uploads/ is writable
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/src ./src
COPY models/cat_dog_model.keras ./models/cat_dog_model.keras
RUN mkdir uploads && chown catdog:catdog uploads

USER catdog

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4)"]

# One worker process (each one loads its own copy of the model) with threads
# for concurrency. Override with GUNICORN_CMD_ARGS if needed.
CMD ["gunicorn", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "1", \
     "--threads", "4", \
     "--timeout", "120", \
     "--worker-tmp-dir", "/dev/shm", \
     "--access-logfile", "-", \
     "catdog.scripts.app:app"]
