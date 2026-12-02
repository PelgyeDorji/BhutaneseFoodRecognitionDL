# CPU-only model service. Build context: model/serve. The trained model is mounted read-only at
# /models (model/saved_models), so retraining never needs a rebuild.
FROM python:3.12.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY server.py .

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 model
USER model

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/health', timeout=4)"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8501", "--workers", "1"]
