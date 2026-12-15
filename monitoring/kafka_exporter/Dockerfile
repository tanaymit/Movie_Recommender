# Kafka exporter. Build context is the repo root (it reuses pipeline/parsing.py):
#   docker build -f monitoring/kafka_exporter/Dockerfile .
FROM python:3.12.15-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PROMETHEUS_DISABLE_CREATED_SERIES=True
WORKDIR /app

COPY monitoring/kafka_exporter/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Only pure, import-light pipeline modules (pipeline/__init__.py is import-free):
# parsing/validation for the lines, cost.py (licence-cost validation, needs
# config.py) and quality.py (W5 drift test, needs numpy and snapshot.py) for
# the continuous cost and drift metrics.
COPY pipeline/__init__.py pipeline/parsing.py pipeline/validation.py pipeline/config.py \
     pipeline/cost.py pipeline/quality.py pipeline/snapshot.py /app/pipeline/
COPY monitoring/__init__.py /app/monitoring/
COPY monitoring/kafka_exporter/__init__.py monitoring/kafka_exporter/parsing.py \
     monitoring/kafka_exporter/continuous.py monitoring/kafka_exporter/exporter.py \
     /app/monitoring/kafka_exporter/

# /state holds the frozen drift reference (a named volume in the compose file).
RUN useradd --system --uid 10001 --no-create-home exporter \
    && mkdir /state && chown exporter /state
USER exporter

EXPOSE 9108
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/metrics' % os.environ.get('EXPORTER_PORT','9108'), timeout=4)"

CMD ["python", "-m", "monitoring.kafka_exporter.exporter"]
