"""
Serving configuration, read from environment variables in one place.

Every setting has a default so `python3 serving/app.py` works from a checkout,
and every one can be overridden per deployment (tmux, Docker, a second
machine) without editing code. The TEAM24_* names are shared with
pipeline/config.py so one env file can drive both.

    Variable                Default                          Purpose
    TEAM24_DATA_DIR         <repo>/data                      Root of raw/, processed/, models/
    TEAM24_API_URL          http://128.2.220.241:8080        Course Movie/User API
    HOST                    0.0.0.0                          Bind address for `python3 serving/app.py`
    PORT                    8082                             Port for `python3 serving/app.py`
    REC_MODEL               b                                a (iALS), b (content), pop
    MODEL_DIR               $TEAM24_DATA_DIR/models          Directory holding model_*.pkl
    MODEL_VERSION           (VERSION file or artifact hash)  Reported by /health
    COLD_START_MODEL_PATH   $MODEL_DIR/cold_start.pkl        Shared cold-start model; "" disables
    COLD_START_USERS_PATH   $TEAM24_DATA_DIR/raw/users.jsonl Preloaded profile cache (optional)
    COLD_START_PROFILES_DB  $MODEL_DIR/profiles.sqlite      Preloaded profiles (read-only SQLite; optional;
                                                             re-checked every 60 s, replace it by rename)
    PROFILE_TTL_SECONDS     86400                            How long a fetched profile is cached
    COLD_START_API_URL      $TEAM24_API_URL                  Live profile lookups; "" disables
    COLD_START_REQUIRED     0                                1: a missing cold-start artifact is "degraded"
    REQUEST_LOG_DIR         (none)                           Durable per-request JSONL dir; "" disables
    REQUEST_LOG_QUEUE_MAX   10000                            Rows buffered before new ones are dropped
    EXPERIMENT_NAME         (none)                           Running experiment; "" = no split at all
    EXPERIMENT_VARIANTS     (none)                           e.g. "control:20,treatment:80" (percentages, sum 100)
    EXPERIMENT_SALT         (none)                           Changing it reshuffles who is in which arm
    EXPERIMENT_SCOPE        all                              all, or cold = enroll only unseen users
    EXPERIMENT_DIVERSIFY_KEEP   0                            E3: ranked slots kept before spreading (0 = module default)
    EXPERIMENT_DIVERSIFY_POOL   0                            E3: candidate pool as a multiple of k (0 = module default)
    DIVERSIFY               0                                1: E3's spreading for every user outside an experiment
                                                             (standing fairness setting, carried across retrains)
    DIVERSIFY_KEEP          0                                ranked slots kept before spreading (0 = module default)
    DIVERSIFY_SALT          (none)                           seed for the per-user order ("" = EXPERIMENT_SALT)

The experiment settings default to off, so the serving path is byte-identical
to before this file mentioned them until a deploy sets EXPERIMENT_NAME.
REQUEST_LOG_DIR is independent of them: the log is also M3's provenance
record, so it is worth running with no experiment configured.
"""

import os
from dataclasses import dataclass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_API_URL = "http://128.2.220.241:8080"


def _get(env, name, default):
    """Unset falls back to the default; an explicit empty string is kept."""
    value = env.get(name)
    return default if value is None else value.strip()


@dataclass(frozen=True)
class ServingConfig:
    data_dir: str = os.path.join(REPO_ROOT, "data")
    api_url: str = DEFAULT_API_URL
    host: str = "0.0.0.0"
    port: int = 8082
    rec_model: str = "b"
    model_dir: str = ""
    model_version: str = ""
    cold_start_model_path: str = ""
    cold_start_users_path: str = ""
    cold_start_api_url: str = ""
    # Preloaded profiles (SQLite), "" when there is none.
    cold_start_profiles_db: str = ""
    profile_ttl_seconds: float = 24 * 3600
    cold_start_required: bool = False
    # Upper bound on a profile lookup inside a request (seconds); the course
    # deadline is 600 ms, so this stays a small fraction of it.
    profile_wait_seconds: float = 0.12
    # Durable per-request log (experiments + provenance); "" = disabled.
    request_log_dir: str = ""
    request_log_queue_max: int = 10_000
    # Online experiment; experiment_name "" means no split is applied.
    experiment_name: str = ""
    experiment_variants: str = ""
    experiment_salt: str = ""
    experiment_scope: str = "all"
    experiment_cost_lambda: float = 0.0
    experiment_diversify_keep: int = 0
    experiment_diversify_pool: int = 0
    # Fairness R2 (serving/diversify.py) for everyone: off unless DIVERSIFY=1.
    diversify: bool = False
    diversify_keep: int = 0
    diversify_salt: str = ""
    # Age filter (serving/safety.py): off unless SAFETY_FILTER=1.
    safety_filter: bool = False
    safety_restricted_movies: str = ""

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        data_dir = _get(env, "TEAM24_DATA_DIR", os.path.join(REPO_ROOT, "data"))
        api_url = (_get(env, "TEAM24_API_URL", "") or DEFAULT_API_URL).rstrip("/")
        model_dir = _get(env, "MODEL_DIR", os.path.join(data_dir, "models"))
        profiles_db = _get(env, "COLD_START_PROFILES_DB", None)
        if profiles_db is None:
            default = os.path.join(model_dir, "profiles.sqlite")
            profiles_db = default if os.path.isfile(default) else ""
        return cls(
            data_dir=data_dir,
            api_url=api_url,
            host=_get(env, "HOST", "0.0.0.0") or "0.0.0.0",
            port=int(_get(env, "PORT", "8082") or 8082),
            rec_model=(_get(env, "REC_MODEL", "b") or "b").lower(),
            model_dir=model_dir,
            model_version=_get(env, "MODEL_VERSION", ""),
            cold_start_model_path=_get(env, "COLD_START_MODEL_PATH",
                                       os.path.join(model_dir, "cold_start.pkl")),
            cold_start_users_path=_get(env, "COLD_START_USERS_PATH",
                                       os.path.join(data_dir, "raw", "users.jsonl")),
            cold_start_api_url=_get(env, "COLD_START_API_URL", api_url).rstrip("/"),
            cold_start_profiles_db=profiles_db,
            profile_ttl_seconds=float(_get(env, "PROFILE_TTL_SECONDS", str(24 * 3600)) or 24 * 3600),
            cold_start_required=_get(env, "COLD_START_REQUIRED", "0") in ("1", "true", "yes"),
            profile_wait_seconds=float(_get(env, "PROFILE_WAIT_SECONDS", "0.12") or 0.12),
            request_log_dir=_get(env, "REQUEST_LOG_DIR", ""),
            request_log_queue_max=int(_get(env, "REQUEST_LOG_QUEUE_MAX", "10000") or 10000),
            experiment_cost_lambda=float(_get(env, "EXPERIMENT_COST_LAMBDA", "0") or 0),
            experiment_diversify_keep=int(_get(env, "EXPERIMENT_DIVERSIFY_KEEP", "0") or 0),
            experiment_diversify_pool=int(_get(env, "EXPERIMENT_DIVERSIFY_POOL", "0") or 0),
            experiment_name=_get(env, "EXPERIMENT_NAME", ""),
            experiment_variants=_get(env, "EXPERIMENT_VARIANTS", ""),
            experiment_salt=_get(env, "EXPERIMENT_SALT", ""),
            experiment_scope=(_get(env, "EXPERIMENT_SCOPE", "all") or "all").lower(),
            diversify=_get(env, "DIVERSIFY", "0") in ("1", "true", "yes"),
            diversify_keep=int(_get(env, "DIVERSIFY_KEEP", "0") or 0),
            diversify_salt=_get(env, "DIVERSIFY_SALT", ""),
            safety_filter=_get(env, "SAFETY_FILTER", "0") in ("1", "true", "yes"),
            safety_restricted_movies=_get(env, "SAFETY_RESTRICTED_MOVIES", "") or os.path.join(
                os.path.dirname(profiles_db) if profiles_db else model_dir, "restricted_movies.json"),
        )
