# DriftGuard serving image — small, single-service, CPU-only.
# Installs runtime-only deps (no mlflow/evidently) and bakes in the trained model
# + the generated drift report so /predict, /drift and /drift-report work with no
# external artifact store. Training/drift/retrain run offline (locally or in CI).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Deps first for layer caching.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# App code + baked artifacts.
COPY src/ ./src/
COPY models/model.json ./models/model.json
COPY reports/drift_report.html reports/drift_summary.json ./reports/

# Run as non-root.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Container self-check. Uses stdlib — no curl needed.
HEALTHCHECK --interval=30s --timeout=3s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2).status==200 else 1)"

# Port is overridable via $PORT; defaults to 8000 to match the local uvicorn command.
CMD ["sh", "-c", "uvicorn src.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
