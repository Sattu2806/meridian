# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim-bookworm
RUN useradd --system --uid 10001 --no-create-home meridian && mkdir -p /state && chown meridian /state
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY data/market ./data/market
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MERIDIAN_DATA=/app/data \
    MERIDIAN_DB=/state/meridian.db \
    MERIDIAN_REPORTS=/state/reports \
    MERIDIAN_BACKUPS=/state/backups \
    MERIDIAN_APPROVAL_CODES=out_of_band \
    MERIDIAN_LOG_LEVEL=INFO
USER meridian
VOLUME /state
EXPOSE 8766
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8766/healthz', timeout=4).status != 200)"]
STOPSIGNAL SIGTERM
CMD ["meridian", "--http", "--host", "0.0.0.0", "--port", "8766"]
