FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY api.py predict.py fraud_pipeline.joblib ./
COPY frontend ./frontend

EXPOSE 8000

CMD [".venv/bin/uvicorn", "api:create_prod_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]