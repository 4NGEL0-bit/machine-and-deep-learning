# Alert Triage Engine — production image.
# Builds a trained model into the image so the service is ready on boot.
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first for layer caching.
COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -e .

# Bake a model artifact so /triage works immediately.
COPY scripts ./scripts
RUN python scripts/generate_data.py --n 5000 && python scripts/train.py

ENV TRIAGE_MODEL_PATH=/app/models/triage.npz
EXPOSE 8000

# Liveness probe hits /health.
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "triage.api:app", "--host", "0.0.0.0", "--port", "8000"]
