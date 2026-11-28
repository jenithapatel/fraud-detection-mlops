# Inference API image. Build from repo root: docker build -f docker/Dockerfile .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRAUD_DATA_DIR=/app/data

WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

# Run as an unprivileged user instead of root, so a bug in the API or a dependency
# can't modify the image or the host files it mounts. UID 1000 matches the default
# user on most Linux hosts, so the mounted data/predictions folder stays writable.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data/predictions \
    && chown -R appuser:appuser /app/data
USER appuser

EXPOSE 8000

# Docker marks the container unhealthy if /health stops answering. /health returns
# 200 even when no model is loaded (it reports "no_model"), so this checks that the
# server is up, not that training has happened. The slim image has no curl, so the
# check uses Python's standard library.
HEALTHCHECK --interval=10s --timeout=3s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"
CMD ["uvicorn", "fraud.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
