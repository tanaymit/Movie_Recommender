"""
Pipeline configuration: every path, URL and Kafka setting in one place.

Values come from environment variables, read at call time (not import time)
so a test or a one-off run can point the pipeline somewhere else with
monkeypatch.setenv / `TEAM24_DATA_DIR=... python -m pipeline ...`.

    TEAM24_DATA_DIR   root for raw/, processed/, models/   (default <repo>/data)
    TEAM24_API_URL    course User/Movie API               (default http://128.2.220.241:8080)
    KAFKA_BOOTSTRAP   Kafka broker (through the SSH tunnel) (default localhost:9092)
    KAFKA_TOPIC       our team's movielog topic            (default movielog24)

serving/config.py reads the same variable names, so one env file configures
both the pipeline and the service.

Stdlib only: models/ import this lazily, and nothing here may pull in pandas,
Kafka or requests.
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_API_URL = "http://128.2.220.241:8080"
DEFAULT_KAFKA_BOOTSTRAP = "localhost:9092"
DEFAULT_KAFKA_TOPIC = "movielog24"


def data_dir():
    return os.environ.get("TEAM24_DATA_DIR") or os.path.join(REPO_ROOT, "data")


def raw_dir():
    return os.path.join(data_dir(), "raw")


def processed_dir():
    return os.path.join(data_dir(), "processed")


def models_dir():
    return os.path.join(data_dir(), "models")


def tuning_path(key):
    """
    The tuning result of THIS run's data dir: <data>/processed/tuning_<model>.json.

    `pipeline tune` always writes it (next to the split it was tuned on) and
    `pipeline train` reads it, only when its recorded split matches. The
    committed copy under evaluation/results/tuning/ is a separate record.
    """
    return os.path.join(processed_dir(), f"tuning_{key}.json")


def raw_path(name):
    """e.g. raw_path("movies.jsonl") -> <data>/raw/movies.jsonl"""
    return os.path.join(raw_dir(), name)


def results_dir():
    """Committed evaluation results (comparison.json, tuning/)."""
    return os.path.join(REPO_ROOT, "evaluation", "results")


def uses_repo_data():
    """True when TEAM24_DATA_DIR is unset or points at <repo>/data."""
    return os.path.realpath(data_dir()) == os.path.realpath(os.path.join(REPO_ROOT, "data"))


def output_results_dir():
    """
    Default place for result files a step writes (tuning, comparisons).

    The committed evaluation/results/ only when running on the repo's own
    data dir; any other TEAM24_DATA_DIR (a scratch or test run) writes to
    <data>/results/ so it can never overwrite the committed record. Pass an
    explicit --output to commit results from elsewhere.
    """
    return results_dir() if uses_repo_data() else os.path.join(data_dir(), "results")


def api_url():
    return (os.environ.get("TEAM24_API_URL") or DEFAULT_API_URL).rstrip("/")


def kafka_bootstrap():
    return os.environ.get("KAFKA_BOOTSTRAP") or DEFAULT_KAFKA_BOOTSTRAP


def kafka_topic():
    return os.environ.get("KAFKA_TOPIC") or DEFAULT_KAFKA_TOPIC
