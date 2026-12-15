"""Spread recommendation exposure across the catalogue, without shared state.

The M4 fairness audit found the 20 most-recommended titles taking 74.3 % of every
delivered slot (Gini 0.9924) against a requirement of 35 % / 0.80: almost every user
is served almost the same list, so the catalogue tail is never seen and the titles
that are seen keep winning. That is a feedback loop the model cannot fix by itself,
because it is a property of what the whole system delivers.

The mitigation re-ranks AFTER the model, in the serving path:

    keep the top `keep` as ranked, then fill the rest of the list from a larger
    candidate pool in an order that depends on the user.

Three properties make this safe to run on a graded, latency-critical endpoint:

  stateless    no counters, no store, nothing shared between workers, so it cannot
               drift between blue and green or add a lock to the request path. The
               only cost is one hash and a shuffle of a list of ~60 strings.
  deterministic  the same user gets the same list back, because the permutation is
               seeded from the user id. A user refreshing the page does not see the
               recommendations churn, and the audit can attribute an outcome to the
               list that was actually shown.
  fail-open    any error returns the model's own list unchanged. A diversity
               mitigation must never be the reason a recommendation request fails.

`keep` is the dial between relevance and spread: at keep = k it is a no-op, at
keep = 0 the whole list is permuted. The deployed value is set by
EXPERIMENT_DIVERSIFY_KEEP (serving/config.py).
"""
import hashlib
import random

DEFAULT_KEEP = 6
DEFAULT_POOL_FACTOR = 3
MAX_POOL_FACTOR = 10


def pool_size(k, pool_factor=DEFAULT_POOL_FACTOR):
    """How many candidates to ask the model for, to have something to spread over."""
    factor = max(1, min(int(pool_factor or DEFAULT_POOL_FACTOR), MAX_POOL_FACTOR))
    return max(k, k * factor)


def _seed(user_id, salt):
    digest = hashlib.sha256(f"{salt}:{user_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def diversify(recs, user_id, k, keep=DEFAULT_KEEP, salt=""):
    """The first k of: the top `keep` as ranked, then the rest shuffled per user.

    Returns a list of at most k ids, order meaningful, duplicates removed. Never
    raises: on any unexpected input the model's own ordering is returned.
    """
    try:
        if k <= 0:
            return []
        ordered, seen = [], set()
        for mid in recs or ():
            mid = str(mid)
            if mid not in seen:
                seen.add(mid)
                ordered.append(mid)
        keep = max(0, min(int(keep), k))
        head, tail = ordered[:keep], ordered[keep:]
        if len(head) >= k or not tail:
            return (head + tail)[:k]
        random.Random(_seed(user_id, salt)).shuffle(tail)
        return (head + tail)[:k]
    except Exception:
        return [str(m) for m in (recs or ())][:max(0, k)]
