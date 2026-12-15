# Inference service for the Team 24 movie recommender.
#
# Model artifacts are NOT baked in: mount a directory with
# model_b_content.pkl and cold_start.pkl (optionally users.jsonl, VERSION) at
# /models, read-only, so a retrained model only needs a container restart.
# Cold start stays live: users unknown to Model B are ranked from their
# self-description, fetched from the User API (TEAM24_API_URL).
# Prometheus metrics (GET /metrics) are merged across gunicorn workers via
# PROMETHEUS_MULTIPROC_DIR, which lives on the /tmp tmpfs (--tmpfs /tmp).
#
#   docker build -t team24/recommender .
#   docker run -d -p 127.0.0.1:8083:8082 -v /path/to/models:/models:ro team24/recommender
#
# Base pinned to an exact tag (python:3.12-slim as of 2026-10, digest
# sha256:cb33f7f771ec...). Bump deliberately.
FROM python:3.12.15-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements-serving.txt requirements-serving.lock ./
RUN pip install -r requirements-serving.txt -c requirements-serving.lock

# Only what the service imports: the app, the model classes it unpickles,
# and the ModelInterface base class they inherit from.
COPY pipeline/__init__.py pipeline/validation.py pipeline/
COPY serving/ serving/
COPY models/ models/
COPY evaluation/__init__.py evaluation/eval_harness.py evaluation/
COPY deploy/gunicorn.conf.py deploy/verify_service.py deploy/

RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin team24
USER team24

ENV PORT=8082 \
    REC_MODEL=b \
    MODEL_DIR=/models \
    TEAM24_DATA_DIR=/models \
    COLD_START_MODEL_PATH=/models/cold_start.pkl \
    COLD_START_REQUIRED=1 \
    COLD_START_USERS_PATH=/models/users.jsonl \
    PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus-multiproc

EXPOSE 8082

# Healthy only when the configured model actually loaded ("status": "ok"),
# not merely when the process answers.
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
    CMD python -c "import json,os,urllib.request as u; r=u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8082'), timeout=2); raise SystemExit(json.load(r).get('status') != 'ok')"

CMD ["gunicorn", "-c", "deploy/gunicorn.conf.py", "serving.app:create_app()"]
