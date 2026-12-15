"""
Prometheus metrics for the inference service, served at GET /metrics.

Metric contract (a Grafana dashboard is built against these names):

    team24_requests_total{route}                 counter
    team24_request_latency_seconds{route}        histogram
    team24_recommendation_list_length            histogram
    team24_profile_fetch_total{outcome}          counter
    team24_profile_lookup_total{source}          counter
    team24_model_info{model,model_version,cold_start_version}   gauge = 1
    team24_model_loaded_timestamp_seconds        gauge
    team24_profile_db_rows                       gauge (0 = no profile DB loaded)
    team24_profile_db_mtime_seconds              gauge (file mtime of the profile DB being served)
    team24_request_log_rows_total{outcome}       counter
    team24_experiment_requests_total{experiment,variant,route}   counter

The experiment counter is deliberately separate from team24_requests_total
rather than a `variant` label on it: adding a label would start new series and
leave the dashboard's existing ones stale. With no experiment running it holds
no series at all.

route is one of ROUTES, outcome one of FETCH_OUTCOMES. No label ever holds a
user or movie ID.

Multiprocess mode. gunicorn runs several worker processes, each with its own
counters, so a scrape answered by one worker would see only its share. When
PROMETHEUS_MULTIPROC_DIR is set (the Docker image sets it, on tmpfs),
prometheus_client keeps every value in a per-process mmap file in that
directory and /metrics merges all of them. deploy/gunicorn.conf.py empties
the directory when the master starts and calls mark_process_dead() when a
worker exits. Without the variable (tests, `python3 serving/app.py`) the
normal in-process registry is used.

The variable is read when prometheus_client is first imported, so it must be
in the environment before this module is imported.

preload_app: this module and the app are imported in the gunicorn master
before it forks. Metric objects created there are fine: on first use in a
worker, prometheus_client sees the new PID and reopens every value in that
worker's own file. But anything the master *writes* goes to the master's
file, which on_starting then deletes. So the model gauges are (re)set in
each worker on its first request (sync_process()), never only at load time.

Gauge mode: "livemax". Every worker reports the same model (it was loaded
once, in the master), so the max across workers is the value; the "live"
variant also drops a worker's file when it exits, and adds no pid label.
"""
import ipaddress
import logging
import os
from datetime import datetime

_MULTIPROC_DIR = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
if _MULTIPROC_DIR:
    # Values are created at import time (unlabeled metrics), so the directory
    # has to exist before the first metric does.
    try:
        os.makedirs(_MULTIPROC_DIR, exist_ok=True)
    except OSError:
        # Serve with per-process metrics rather than not at all.
        os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
        _MULTIPROC_DIR = None

from prometheus_client import (CONTENT_TYPE_LATEST, REGISTRY, CollectorRegistry,  # noqa: E402
                               Counter, Gauge, Histogram, generate_latest, multiprocess)

ROUTES = ("known", "cold_start", "cold_start_popular", "invalid", "error")
FETCH_OUTCOMES = ("ok", "not_found", "timeout", "error", "busy", "wait_timeout")
LOOKUP_SOURCES = ("cache", "db", "api", "none")
# written: on disk. dropped: queue was full. error: the sink gave up.
REQUEST_LOG_OUTCOMES = ("written", "dropped", "error")
LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1, 2)
LENGTH_BUCKETS = (0, 1, 5, 10, 15, 19, 20)

REQUESTS = Counter("team24_requests_total",
                   "Recommendation requests answered, by how they were served.", ["route"])
LATENCY = Histogram("team24_request_latency_seconds",
                    "Time to answer a recommendation request, in seconds.", ["route"],
                    buckets=LATENCY_BUCKETS)
LIST_LENGTH = Histogram("team24_recommendation_list_length",
                        "Number of movies in each recommendation response.",
                        buckets=LENGTH_BUCKETS)
PROFILE_FETCH = Counter("team24_profile_fetch_total",
                        "User API profile lookups for cold-start users, by outcome.", ["outcome"])
PROFILE_LOOKUP = Counter("team24_profile_lookup_total",
                         "Cold-start profile lookups, by where the profile came from "
                         "(cache, db = preloaded SQLite, api, none = no profile).", ["source"])
REQUEST_LOG = Counter("team24_request_log_rows_total",
                      "Durable request-log rows, by outcome (written, dropped = queue "
                      "full, error = sink disabled).", ["outcome"])
SAFETY = Counter("team24_safety_filter_total",
                 "Age filter decisions per request (filtered = restricted movies removed, "
                 "clean = minor with nothing to remove, no_limit = 18+, unknown_age).", ["outcome"])
SAFETY_REMOVED = Counter("team24_safety_removed_movies_total",
                         "Restricted (R/NC-17) movies removed from minors' lists.")
EXPERIMENT_REQUESTS = Counter("team24_experiment_requests_total",
                              "Requests answered while enrolled in an experiment, by arm.",
                              ["experiment", "variant", "route"])
MODEL_INFO = Gauge("team24_model_info", "The loaded model; always 1.",
                   ["model", "model_version", "cold_start_version"], multiprocess_mode="livemax")
MODEL_LOADED = Gauge("team24_model_loaded_timestamp_seconds",
                     "Unix time at which the served model was loaded.", multiprocess_mode="livemax")

PROFILE_DB_ROWS = Gauge("team24_profile_db_rows",
                        "Rows in the preloaded profile SQLite file being served (0: none loaded).",
                        multiprocess_mode="livemax")
PROFILE_DB_MTIME = Gauge("team24_profile_db_mtime_seconds",
                         "Modification time (Unix seconds) of the profile SQLite file being served.",
                         multiprocess_mode="livemax")

# Create every series up front, so dashboards see zeros instead of gaps.
for _route in ROUTES:
    REQUESTS.labels(_route)
    LATENCY.labels(_route)
for _outcome in FETCH_OUTCOMES:
    PROFILE_FETCH.labels(_outcome)
for _source in LOOKUP_SOURCES:
    PROFILE_LOOKUP.labels(_source)
for _outcome in REQUEST_LOG_OUTCOMES:
    REQUEST_LOG.labels(_outcome)
# EXPERIMENT_REQUESTS is left empty on purpose: its labels are only known once
# an experiment is configured, and no series is better than a wrong one.

# Who may read /metrics: the port is public, so only loopback and private
# networks (Prometheus on this host or in a container on a Docker bridge).
ALLOWED_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))

_model = {"labels": None, "loaded": None, "pid": None}
logger = logging.getLogger("recommendation_service.metrics")


def _never_raise(fn):
    """Metrics must never cost a response: log and carry on."""
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            logger.exception("Recording metrics failed")
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    return wrapper


def multiprocess_enabled():
    return bool(_MULTIPROC_DIR)


@_never_raise
def observe_request(route, seconds, length=None):
    REQUESTS.labels(route).inc()
    LATENCY.labels(route).observe(seconds)
    if length is not None:
        LIST_LENGTH.observe(length)


@_never_raise
def record_profile_fetch(outcome):
    if outcome in FETCH_OUTCOMES:
        PROFILE_FETCH.labels(outcome).inc()


@_never_raise
def record_profile_lookup(source):
    if source in LOOKUP_SOURCES:
        PROFILE_LOOKUP.labels(source).inc()


@_never_raise
def record_request_log(outcome):
    """Called by serving/request_log.py for every row it queues or loses."""
    if outcome in REQUEST_LOG_OUTCOMES:
        REQUEST_LOG.labels(outcome).inc()


@_never_raise
def record_safety(outcome, removed=0):
    SAFETY.labels(str(outcome)).inc()
    if removed:
        SAFETY_REMOVED.inc(removed)


@_never_raise
def record_experiment_request(experiment, variant, route):
    """One answered request in an experiment arm; lets a broken split show up
    on the dashboard within minutes instead of at analysis time."""
    EXPERIMENT_REQUESTS.labels(str(experiment), str(variant), str(route)).inc()


@_never_raise
def record_profile_db(rows, mtime):
    """Called by each worker when it (re)opens the profile DB."""
    PROFILE_DB_ROWS.set(rows)
    PROFILE_DB_MTIME.set(mtime)


def _timestamp(iso):
    try:
        return datetime.fromisoformat(iso).timestamp()
    except (TypeError, ValueError):
        return None


@_never_raise
def set_model(info):
    """Remember what is loaded (from Recommender.info()) and publish it."""
    _model["labels"] = (str(info.get("model")), str(info.get("model_version")),
                        str((info.get("cold_start") or {}).get("version") or "none"))
    _model["loaded"] = _timestamp(info.get("loaded_at"))
    _model["pid"] = None
    sync_process()


@_never_raise
def sync_process():
    """Set the model gauges once in each process (see the module docstring)."""
    if _model["labels"] is None or _model["pid"] == os.getpid():
        return
    _model["pid"] = os.getpid()
    MODEL_INFO.clear()  # one model per process; a rebuilt app (tests) replaces it
    MODEL_INFO.labels(*_model["labels"]).set(1)
    if _model["loaded"] is not None:
        MODEL_LOADED.set(_model["loaded"])


def scrape_allowed(remote_addr):
    try:
        address = ipaddress.ip_address((remote_addr or "").split("%", 1)[0])
    except ValueError:
        return False
    if getattr(address, "ipv4_mapped", None):
        address = address.ipv4_mapped
    return any(address in network for network in ALLOWED_NETWORKS)


def render():
    """(body, content type) for a scrape, merged across workers if needed."""
    if _MULTIPROC_DIR:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=_MULTIPROC_DIR)
    else:
        registry = REGISTRY
    return generate_latest(registry), CONTENT_TYPE_LATEST

