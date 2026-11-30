FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENVANTER_HOST=0.0.0.0 \
    ENVANTER_PORT=8001 \
    ENVANTER_DB_PATH=/app/data/envanter.db

WORKDIR /app

COPY pyproject.toml README.md* ./
COPY servers ./servers

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && mkdir -p /app/data

EXPOSE 8001

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3)"

CMD ["python", "-m", "servers.envanter.server"]
