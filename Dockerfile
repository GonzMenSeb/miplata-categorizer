FROM python:3.12-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Dependencies only, installed from a stub package so that this layer depends on
# pyproject.toml alone. With the real `src` copied first, every source change reinstalled
# all dependencies (20 to 40 s) and produced a new ~105 MB site-packages layer that was
# then pushed and pulled on every build. The application itself is not installed into
# site-packages: the runtime image runs it from /app/src (PYTHONPATH below), which wins
# over anything installed.
COPY pyproject.toml ./
RUN mkdir -p src/categorizer && touch src/categorizer/__init__.py \
    && pip install --prefix=/install .


FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1001 app \
    && useradd --uid 1001 --gid 1001 --create-home --shell /usr/sbin/nologin app

WORKDIR /app

COPY --from=builder /install /usr/local
COPY src /app/src
COPY config /app/config
COPY alembic /app/alembic
COPY alembic.ini /app/alembic.ini
COPY scripts /app/scripts
COPY training /app/training

RUN mkdir -p /app/artifacts && chown -R app:app /app

USER app

ENV CATEGORIZER_PORT=8000
EXPOSE 8000

# Gunicorn would be overkill for this CPU-bound box; one uvicorn worker + a
# threadpool is fine for the expected concurrency profile.
CMD ["python", "-m", "uvicorn", "categorizer.main:app", "--host", "0.0.0.0", "--port", "8000"]
