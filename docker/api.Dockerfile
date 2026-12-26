# Replay API (src/api). Code and libraries only: datasets/processed, results/ and models/ner are mounted at run time
# (docker-compose.yml), so no data - in particular nothing derived from US Accidents (CC BY-NC-SA) - is in the image.
FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TRAFFIC_API_CACHE_DIR=/app/api_cache
WORKDIR /app
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt
COPY src/ src/
RUN useradd --create-home --uid 1000 app && mkdir -p /app/api_cache && chown -R app:app /app /app/api_cache
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
