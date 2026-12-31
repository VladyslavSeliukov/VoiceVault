FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

RUN groupadd -r appgroup && useradd -r -g appgroup appuser

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV UV_COMPILE_BYTECODE=1
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY manage.py ./
COPY config ./config
COPY answers ./answers

# Only collects the styles of the admin. The settings want values, but nothing is
# signed with this key and no database is asked.
RUN REVIEW_SECRET_KEY=build POSTGRES_USER=build POSTGRES_PASSWORD=build \
    python manage.py collectstatic --noinput

USER appuser

CMD ["gunicorn", "config.wsgi", "--bind", "0.0.0.0:8001", "--workers", "2"]
