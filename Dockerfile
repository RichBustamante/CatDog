# syntax=docker/dockerfile:1

# TensorFlow 2.20 (used only to convert the model) ships wheels for Python 3.11-3.13.
ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.11.21

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# -----------------------
# Base for the stages that install dependencies with uv
# -----------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS uv-base

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# -----------------------
# Export stage: convert the Keras model to ONNX with TensorFlow.
# Runs on the build machine's own platform: the .onnx file is the same for
# every target, and TensorFlow can't run on CPUs without AVX.
# -----------------------
FROM --platform=$BUILDPLATFORM uv-base AS export

ENV TF_CPP_MIN_LOG_LEVEL=2

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups --group train --no-install-project

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY models/cat_dog_model.keras ./models/cat_dog_model.keras
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group train \
 && .venv/bin/export-onnx

# -----------------------
# Build stage: install only the web service's dependencies (no TensorFlow)
# -----------------------
FROM uv-base AS build

# Dependencies first, so editing source code doesn't reinstall them
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups --no-install-project

# Then the project itself. It stays an editable install on purpose:
# constants.py locates models/ relative to the source tree (/app).
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups

# -----------------------
# Runtime stage: same Python base, no uv, no build cache, non-root user
# -----------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

RUN groupadd --system --gid 10001 catdog \
 && useradd --system --uid 10001 --gid catdog --no-create-home --shell /usr/sbin/nologin catdog

WORKDIR /app

# Owned by root and read-only to the app user; only uploads/ is writable
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/src ./src
COPY --from=export /app/models/cat_dog_model.onnx ./models/cat_dog_model.onnx
RUN mkdir uploads && chown catdog:catdog uploads

USER catdog

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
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
