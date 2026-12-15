"""
Age-appropriate recommendations (M4 safety): no R-rated movie for users under 17 and
no NC-17 movie for users under 18, using the US certification of each movie.

Audit, 2026-11-30 14:30 to 2026-12-02 UTC (request log, users under 17): 49-51 % of all
recommended slots were R or NC-17, and every single list held at least one.

How it works
- restricted movies: {movie_id: "R" | "NC-17"} from movies.jsonl (`python -m pipeline
  safety-list`), a small JSON next to the profile DB; the most restrictive US
  certification of a movie counts (a theatrical R beats an unrated re-release).
- the user's age: the profile DB (`profiles.sqlite`, column `age`, from the User API).
  The lookup is one primary-key read, so adults pay ~10 microseconds per request.
- for a user it applies to, the recommender is asked for more candidates and the
  restricted ones are dropped; the list is refilled from the non-restricted
  popular movies.

Deliberately not covered (reported as limitations): users with no known age are not
filtered; movies without a US certification (NR or none: ~41 % of the catalog) are not
filtered; the edge's fallback popular list (served only when the app does not answer
in time) is not age-aware.

Off unless SAFETY_FILTER=1, so it can be switched off without a rebuild.
"""
import json
import logging

from serving import metrics

logger = logging.getLogger(__name__)

# Certification -> minimum age that may be recommended it.
MIN_AGE = {"R": 17, "NC-17": 18}
ORDER = ["G", "PG", "PG-13", "R", "NC-17"]   # least to most restrictive
OVERFETCH = 3                                 # ask the model for k * 3 candidates


def us_certification(movie):
    """The most restrictive US certification of a movies.jsonl record, or None."""
    found = set()
    for res in ((movie.get("release_dates") or {}).get("results") or []):
        if isinstance(res, dict) and res.get("iso_3166_1") == "US":
            for rel in res.get("release_dates") or []:
                cert = (rel.get("certification") or "").strip() if isinstance(rel, dict) else ""
                if cert in ORDER:
                    found.add(cert)
    return max(found, key=ORDER.index) if found else None


def load_restricted(path):
    with open(path) as f:
        data = json.load(f)
    restricted = data.get("movies", data) if isinstance(data, dict) else {}
    return {str(m): c for m, c in restricted.items() if c in MIN_AGE}


class SafetyFilter:
    """
    restricted  {movie_id: certification} of movies with an age limit
    ages        callable uid -> age (int) or None
    """

    def __init__(self, restricted, ages, source=None):
        self.ages = ages
        self.source = source
        self.restricted = dict(restricted)
        # The blocked set depends only on the age bracket: precompute both.
        self._blocked = {}
        for age in (16, 17):
            certs = {c for c, min_age in MIN_AGE.items() if age < min_age}
            self._blocked[age] = frozenset(m for m, c in self.restricted.items() if c in certs)

    def blocked_for(self, uid):
        """The movies this user must not be recommended, or None if no limit applies."""
        age = self.ages(uid)
        if not isinstance(age, int) or isinstance(age, bool):
            metrics.record_safety("unknown_age")
            return None
        if age >= max(MIN_AGE.values()):
            metrics.record_safety("no_limit")
            return None
        return self._blocked[16 if age < 17 else 17]

    def filter(self, recs, blocked, k, fill=()):
        """recs without blocked movies, refilled from fill, at most k."""
        out = [m for m in recs if m not in blocked]
        # What the user would have seen without the filter: the top k of recs.
        removed = sum(1 for m in recs[:k] if m in blocked)
        if len(out) < k:
            seen = set(out)
            for m in fill:
                if m not in blocked and m not in seen:
                    out.append(m)
                    seen.add(m)
                    if len(out) >= k:
                        break
        metrics.record_safety("filtered" if removed > 0 else "clean", removed=max(removed, 0))
        return out[:k]

    def info(self):
        return {"enabled": True, "restricted_movies": len(self.restricted),
                "rule": "R under 17, NC-17 under 18 (US certification)", "source": self.source}


def load_safety(enabled, path, ages):
    """(SafetyFilter or None, error or None). Never raises: a broken list must not stop serving."""
    if not enabled:
        return None, None
    try:
        restricted = load_restricted(path)
    except (OSError, ValueError) as exc:
        logger.error("SAFETY_FILTER=1 but the restricted-movie list %s is unusable (%s); "
                     "serving WITHOUT the age filter", path, exc)
        return None, f"safety list unusable: {type(exc).__name__}"
    logger.info("Safety filter on: %d restricted movies from %s", len(restricted), path)
    return SafetyFilter(restricted, ages, source=path), None
