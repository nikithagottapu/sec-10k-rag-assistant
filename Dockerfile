# API image: the finished Chroma index is baked in (about 59 MB), so the service needs no database.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CACHE_DIR=/tmp/cache

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ask.py api.py guardrails.py agent.py calculator.py ./
COPY static ./static
COPY data/chroma ./data/chroma
COPY data/index_version.txt ./data/index_version.txt

# Run as a non-root user; the caches are written to /tmp/cache and are lost on restart (that is fine).
RUN useradd --create-home appuser && mkdir -p /tmp/cache && chown -R appuser /app /tmp/cache
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# One worker: each worker loads its own copy of the index. Scale by adding instances instead.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
