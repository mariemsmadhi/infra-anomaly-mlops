FROM python:3.12-slim-bookworm AS dependencies
WORKDIR /app
RUN pip install --no-cache-dir poetry==2.5.3
COPY pyproject.toml poetry.lock ./
RUN POETRY_VIRTUALENVS_IN_PROJECT=true poetry install --only main --no-interaction --no-ansi

FROM python:3.12-slim-bookworm
WORKDIR /app
COPY --from=dependencies /app/.venv /app/.venv
COPY api/ api/
ENV PATH="/app/.venv/bin:$PATH"
ENV MODEL_DIR=/app/models/current
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
