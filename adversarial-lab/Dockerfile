# Adversarial Lab — production image.
# Trains and bakes the standard model into the image so /classify + /attack work on boot.
FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY scripts ./scripts
RUN python scripts/generate_data.py --n 4000 && python scripts/train.py --weights /tmp/weights.json

ENV ADVLAB_MODEL_PATH=/app/models/standard.npz
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "advlab.api:app", "--host", "0.0.0.0", "--port", "8000"]
