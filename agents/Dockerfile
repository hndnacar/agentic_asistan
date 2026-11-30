FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENT_API_HOST=0.0.0.0 \
    AGENT_API_PORT=8000 \
    CONFIG_PATH=/app/config.yaml

WORKDIR /app

COPY pyproject.toml README.md config.yaml ./
COPY servers ./servers
COPY agents ./agents
COPY docs ./docs

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[agents]" \
    && mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "agents.api"]
