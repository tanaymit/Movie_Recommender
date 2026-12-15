"""
Model loading for the prediction service.

Builds a Recommender from a ServingConfig: the selected candidate model, the
optional shared cold-start model, and the profile store it reads signup
self-descriptions from. Recommender.recommend() is the single entry point the
Flask app calls, and it always returns a well-formed list.

Which model is served is controlled by REC_MODEL (see serving/config.py):

    REC_MODEL=b   -> Model B, content-based + popularity prior (default, deployed)
    REC_MODEL=a   -> Model A, collaborative filtering (iALS)
    REC_MODEL=pop -> popularity baseline only (no model artifact needed)

Nothing is loaded at import time. Tests build a Recommender directly from
fakes; production calls load_recommender(ServingConfig.from_env()).
"""

import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone

from serving.diversify import DEFAULT_KEEP, diversify, pool_size
from serving.experiments import DIVERSIFIED, NO_SELF_DESCRIPTION, COST_AWARE

logger = logging.getLogger("recommendation_service.model_loader")

# Served when no model artifact can be loaded at all, so the endpoint always
# returns a well-formed 20-item list within the latency budget.
BASELINE_RECOMMENDATIONS = [
    "the+shawshank+redemption+1994",
    "the+godfather+1972",
    "pulp+fiction+1994",
    "schindlers+list+1993",
    "the+silence+of+the+lambs+1991",
    "forrest+gump+1994",
    "the+matrix+1999",
    "star+wars+1977",
    "the+usual+suspects+1995",
    "raiders+of+the+lost+ark+1981",
    "fight+club+1999",
    "goodfellas+1990",
    "se7en+1995",
    "american+beauty+1999",
    "the+godfather+part+ii+1974",
    "saving+private+ryan+1998",
    "one+flew+over+the+cuckoos+nest+1975",
    "casablanca+1942",
    "back+to+the+future+1985",
    "12+angry+men+1957",
]


def backfill(recs, k, filler=BASELINE_RECOMMENDATIONS):
    """
    Return at most k unique IDs: recs in order, topped up from filler.

    Models can return short lists (tiny catalog, everything already seen) and
    could in principle repeat an ID, so every path goes through this.
    """
    out, seen = [], set()
    for source in (recs or (), filler):
        for mid in source:
            mid = str(mid)
            if mid not in seen:
                out.append(mid)
                seen.add(mid)
                if len(out) >= k:
                    return out
    return out


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def artifact_version(path, model_dir=None):
    """
    Short identifier for the loaded artifact, reported by /health.

    A VERSION file next to the artifacts (written by the training pipeline)
    wins; otherwise the first 12 hex digits of the file's SHA-256, so two
    deploys of the same file report the same version.
    """
    if model_dir:
        marker = os.path.join(model_dir, "VERSION")
        try:
            with open(marker) as f:
                text = f.read(128).strip()
            if text:
                return text.splitlines()[0][:64]
        except OSError:
            pass
    if not path or not os.path.exists(path):
        return "none"
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()[:12]


class Recommender:
    """
    One loaded serving configuration: candidate model + optional cold start.

    model         object with recommend(user_id, n) and has_user()/user2idx,
                  or None for the popularity baseline
    cold_model    object with recommend(profile, n), or None
    profiles      object with get(uid) -> profile dict or None, or None
    """

    def __init__(self, model=None, name="popularity baseline", cold_model=None,
                 profiles=None, version="none", artifact=None, online_profiles=False,
                 cold_start_version=None, load_error=None, loaded_at=None,
                 cold_start_error=None, profile_cache=None, metadata=None, cost_ranker=None,
                 diversify_keep=0, diversify_pool=0, diversify_salt="",
                 diversify_all=False, safety=None, safety_error=None):
        self.cost_ranker = cost_ranker
        self.safety = safety
        self.safety_error = safety_error
        # E3 (M4 fairness R2). 0 means "module default", so an unset env var still
        # gives the documented behaviour rather than keep=0, which would permute
        # the whole list.
        self.diversify_keep = diversify_keep or DEFAULT_KEEP
        self.diversify_pool = diversify_pool
        self.diversify_salt = diversify_salt
        # DIVERSIFY=1: E3's treatment, adopted for every request that no experiment
        # arm claims (variant None). A running experiment's arms still decide.
        self.diversify_all = bool(diversify_all)
        self.model = model
        self.name = name
        self.cold_model = cold_model
        self.profiles = profiles
        self.version = version
        self.artifact = artifact
        self.online_profiles = online_profiles
        self.cold_start_version = cold_start_version
        self.load_error = load_error
        self.cold_start_error = cold_start_error
        self.profile_cache = profile_cache
        self.metadata = metadata
        self.loaded_at = loaded_at or _utc_now()

    @property
    def cold_start_enabled(self):
        return self.cold_model is not None

    def display_name(self):
        return self.name + (" + shared cold start" if self.cold_start_enabled else "")

    def info(self):
        """
        Fields reported by /health; deploy scripts check these.

        "degraded" means something configured did not load: the candidate
        model, or a cold-start artifact that exists but is broken. The
        Docker HEALTHCHECK then reports unhealthy.
        """
        # A safety filter that was asked for but did not load is an error too: the
        # deploy's verification then refuses the container instead of serving unfiltered.
        errors = [e for e in (self.load_error, self.cold_start_error, self.safety_error) if e]
        fetches = None
        if self.cold_start_enabled and self.profiles is not None and hasattr(self.profiles, "stats"):
            fetches = self.profiles.stats.snapshot()
        profile_db = None
        if self.cold_start_enabled and hasattr(self.profiles, "db_info"):
            profile_db = self.profiles.db_info()
        return {
            "status": "degraded" if errors else "ok",
            "model": self.display_name(),
            "model_version": self.version,
            "artifact": os.path.basename(self.artifact) if self.artifact else None,
            "loaded_at": self.loaded_at,
            "metadata": self.metadata,
            "cold_start": {
                "enabled": self.cold_start_enabled,
                "online_profiles": bool(self.cold_start_enabled and self.online_profiles),
                "version": self.cold_start_version,
                "profile_cache": self.profile_cache,
                "profile_db": profile_db,
                # Per gunicorn worker: whichever worker answers /health.
                "profile_api": fetches,
            },
            "cost_aware": self.cost_ranker.info() if self.cost_ranker else None,
            "diversify": ({"enabled": True, "keep": self.diversify_keep, "scope": "requests outside an experiment"}
                          if self.diversify_all else {"enabled": False}),
            "safety": self.safety.info() if self.safety else
                      {"enabled": False, "error": self.safety_error},
            "error": "; ".join(errors) or None,
        }

    def is_cold(self, uid):
        """A user the selected model has never seen in training."""
        if self.model is None:
            return True
        if hasattr(self.model, "has_user"):
            return not self.model.has_user(uid)
        if hasattr(self.model, "user2idx"):
            return uid not in self.model.user2idx
        return False

    def popular(self, k=20):
        """Best available non-personalized list (the model's own, if any)."""
        own = getattr(self.model, "popular_movies", None) or ()
        return backfill(list(own), k)

    def recommend(self, user_id, k=20, variant=None):
        """
        Return up to k unique movie IDs for this user, best first.

        Never raises: any failure degrades to the popularity baseline so the
        endpoint always answers with a well-formed list.
        """
        return self.recommend_with_route(user_id, k, variant=variant)[0]

    def _spread(self, recs, uid, k):
        """E3's treatment: the same titles, redistributed across users (R2)."""
        return diversify(recs, uid, k, keep=self.diversify_keep, salt=self.diversify_salt)

    def recommend_with_route(self, user_id, k=20, variant=None):
        """
        The age filter around _recommend_with_route (serving/safety.py): for a user
        it applies to, ask for OVERFETCH x k candidates, drop restricted movies and
        refill from the non-restricted popular list. Everyone else: unchanged.
        """
        if self.safety is None or k <= 0:
            return self._recommend_with_route(user_id, k, variant)
        try:
            blocked = self.safety.blocked_for(str(user_id))
        except Exception as exc:   # The filter must never break serving.
            logger.error("safety age lookup failed for user %s: %s", user_id, exc)
            blocked = None
        if not blocked:
            return self._recommend_with_route(user_id, k, variant)
        from serving.safety import OVERFETCH
        recs, route = self._recommend_with_route(user_id, k * OVERFETCH, variant)
        own = list(getattr(self.model, "popular_movies", None) or ())
        return self.safety.filter(recs, blocked, k, fill=own + list(BASELINE_RECOMMENDATIONS)), route

    def _recommend_with_route(self, user_id, k=20, variant=None):
        """
        recommend(), plus how the list was produced (a serving.metrics route):

            known               the selected model knows this user
            cold_start          unknown user, ranked from their profile
            cold_start_popular  unknown user, no profile in time: popularity
            error               something failed: the baseline list

        `variant` is the experiment arm serving/app.py assigned this request,
        or None when no experiment is configured. Arms branch HERE rather than
        in app.py, so the arm that was assigned, the arm that was logged and
        the arm that served are the same by construction.

        The one arm with a behaviour today is NO_SELF_DESCRIPTION, E1's
        control: a cold user in it gets the popularity list and no profile is
        fetched at all, so the comparison is against the self-description
        ranking rather than against "the profile happened to be missing".
        Every other name is served exactly as usual -- a pure holdout.
        """
        if k <= 0:
            return [], "known"
        uid = str(user_id)
        if variant is None and self.diversify_all:
            variant = DIVERSIFIED
        try:
            cold = self.is_cold(uid)
            if cold and variant == NO_SELF_DESCRIPTION:
                # E1 control. popular() already backfills to k. Route stays
                # cold_start_popular (it IS the popularity answer for an
                # unknown user); the request log's `variant` is what separates
                # this from a profile that did not arrive in time.
                return self.popular(k), "cold_start_popular"
            if cold and self.cold_model is not None:
                profile = self.profiles.get(uid) if self.profiles is not None else None
                # Backfilled like the main path: a small cold-start catalog can
                # rank fewer than k movies.
                route = "cold_start" if profile is not None else "cold_start_popular"
                if variant == DIVERSIFIED:
                    pool = self.cold_model.recommend(profile, n=pool_size(k, self.diversify_pool))
                    return backfill(self._spread(pool, uid, k), k), route
                return backfill(self.cold_model.recommend(profile, n=k), k), route
            # Without a cold-start model an unknown user gets the model's own
            # non-personalized answer (or the baseline).
            route = "cold_start_popular" if cold else "known"
            if self.model is not None:
                if not cold and variant == COST_AWARE and self.cost_ranker is not None:
                    recs = self.cost_ranker.recommend(self.model, uid, n=k)
                elif variant == DIVERSIFIED:
                    recs = self._spread(
                        self.model.recommend(uid, n=pool_size(k, self.diversify_pool)), uid, k)
                else:
                    recs = self.model.recommend(uid, n=k)
                if recs:
                    return backfill(recs, k), route
        except Exception as exc:
            logger.error("recommend() failed for user %s: %s", uid, exc, exc_info=True)
            return BASELINE_RECOMMENDATIONS[:k], "error"
        return BASELINE_RECOMMENDATIONS[:k], route

    def close(self):
        if self.profiles is not None and hasattr(self.profiles, "close"):
            self.profiles.close()


# ----------------------------------------------------------------- loading

def _first_existing(model_dir, names):
    paths = [os.path.join(model_dir, n) for n in names]
    return next((p for p in paths if os.path.exists(p)), paths[0])


def _load_model_a(model_dir):
    from models.model_a.collaborative_filtering import CollaborativeFilteringALS
    path = _first_existing(model_dir, ["model_a_als.pkl", "model_a.pkl"])
    model = CollaborativeFilteringALS()
    model.load(path)
    return model, "Model A (iALS)", path


def _load_model_b(model_dir):
    from models.model_b.content_based import ContentBasedRecommender
    path = _first_existing(model_dir, ["model_b_content.pkl", "model_b.pkl"])
    model = ContentBasedRecommender()
    model.load(path)
    return model, "Model B (content-based)", path


LOADERS = {"a": _load_model_a, "b": _load_model_b}


def load_cold_start(config):
    """
    Load the shared cold-start model and profile store.

    Returns (cold_model, profiles, error, cache_stats). error is set when an
    artifact is present but broken, or required (COLD_START_REQUIRED) but
    missing, so /health can say "degraded" instead of silently serving
    without cold start.
    """
    path = config.cold_start_model_path
    if not path:
        logger.info("Cold start disabled (COLD_START_MODEL_PATH is empty)")
        return None, None, None, None
    if not os.path.exists(path):
        logger.warning("Cold-start artifact %s not found; cold users get the candidate model", path)
        error = f"cold-start artifact {os.path.basename(path)} not found" if config.cold_start_required else None
        return None, None, error, None
    try:
        from models.cold_start import ColdStartRecommender, read_profiles
        from serving.user_profiles import MAX_DESCRIPTION_CHARS, ProfileStore, http_fetcher
        cold_model = ColdStartRecommender.load(path)
        cache_stats = {}
        initial = read_profiles(config.cold_start_users_path, stats=cache_stats,
                                max_chars=MAX_DESCRIPTION_CHARS)
        if cache_stats.get("bad_lines"):
            logger.warning("Skipped %d malformed lines in %s", cache_stats["bad_lines"],
                           config.cold_start_users_path)
        api = config.cold_start_api_url
        db = config.cold_start_profiles_db
        if db and not os.path.isfile(db):
            # Still handed to the store: it re-checks the path every 60 s, so
            # a refresher that creates the file later is picked up.
            logger.warning("Profile DB %s not found yet; using cache and API until it appears", db)
        profiles = ProfileStore(initial=initial, fetcher=http_fetcher(api) if api else None,
                                wait_seconds=config.profile_wait_seconds,
                                ttl=config.profile_ttl_seconds,
                                db_path=db or None)
        logger.info("Loaded shared cold-start model from %s (online profiles: %s, cached: %d)",
                    path, bool(api), len(initial))
        return cold_model, profiles, None, cache_stats
    except Exception as exc:
        logger.exception("Cold-start artifact failed to load; keeping candidate fallback")
        return None, None, f"cold start failed to load: {type(exc).__name__}", None


def read_metadata(model_dir):
    """
    A few fields of the bundle's metadata.json (written by the pipeline's
    promote step) for /health, or None if there is none or it is unreadable.
    """
    try:
        with open(os.path.join(model_dir, "metadata.json")) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    keys = ("version", "model", "trained_at", "training_cutoff", "git_commit", "git_dirty",
            "pop_weight", "pop_weight_source")
    return {k: meta[k] for k in keys if k in meta and isinstance(meta[k], (str, int, float, bool))}


def load_recommender(config):
    """Load the configured model once at service startup. Never raises."""
    started = time.perf_counter()
    cold_model, profiles, cold_error, cache_stats = load_cold_start(config)
    cold_version = (artifact_version(config.cold_start_model_path)
                    if cold_model is not None else None)
    from serving.safety import load_safety
    ages = (lambda uid: profiles.age(uid)) if hasattr(profiles, "age") else (lambda uid: None)
    safety, safety_error = load_safety(config.safety_filter, config.safety_restricted_movies, ages)
    common = dict(cold_model=cold_model, profiles=profiles, cold_start_version=cold_version,
                  online_profiles=bool(config.cold_start_api_url), cold_start_error=cold_error,
                  profile_cache=cache_stats, metadata=read_metadata(config.model_dir),
                  diversify_keep=(getattr(config, "diversify_keep", 0)
                                  or getattr(config, "experiment_diversify_keep", 0)),
                  diversify_pool=getattr(config, "experiment_diversify_pool", 0),
                  diversify_salt=(getattr(config, "diversify_salt", "")
                                  or getattr(config, "experiment_salt", "")),
                  diversify_all=getattr(config, "diversify", False),
                  safety=safety, safety_error=safety_error)

    choice = config.rec_model
    error = None
    if choice in LOADERS:
        try:
            model, name, path = LOADERS[choice](config.model_dir)
            version = config.model_version or artifact_version(path, config.model_dir)
            logger.info("Loaded %s from %s (version %s) in %.1fs",
                        name, path, version, time.perf_counter() - started)
            return Recommender(model, name, version=version, artifact=path, **common)
        except Exception as exc:
            error = f"failed to load model {choice!r}: {type(exc).__name__}"
            logger.error("Failed to load model %r: %s. Falling back to popularity.",
                         choice, exc, exc_info=True)
    elif choice != "pop":
        error = f"unknown REC_MODEL {choice!r}"
        logger.warning("Unknown REC_MODEL=%r; serving popularity baseline.", choice)

    return Recommender(None, "popularity baseline", load_error=error, **common)
