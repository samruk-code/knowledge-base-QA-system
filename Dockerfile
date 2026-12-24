# One image for the API, the ingest job and the Streamlit front end.
FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim

# PyTorch is large, so a slow network gets a long timeout.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
WORKDIR /app

# Dependencies first, so that a change to the code does not install them again.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY docs/corpus ./docs/corpus
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

# The embedding model is downloaded on first run into this directory, which compose keeps
# in a volume.
RUN useradd --create-home app && mkdir -p /app/models && chown app /app/models
USER app
ENV PATH="/app/.venv/bin:$PATH" HF_HOME=/app/models

EXPOSE 8000
CMD ["uvicorn", "kbqa.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
