# Phish Detector — production image.
# Trains and bakes a model into the image so /classify works on boot.
FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY scripts ./scripts
RUN python scripts/generate_data.py --n 6000 && python scripts/train.py --weights /tmp/weights.json

ENV PHISHDETECT_MODEL_PATH=/app/models/phishdetect.npz
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "phishdetect.api:app", "--host", "0.0.0.0", "--port", "8000"]
