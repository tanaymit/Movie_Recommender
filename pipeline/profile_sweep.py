"""
Resumable full user-ID sweep for the profile refresher.

The served-ids pass of profiles-refresh only learns about users the app has
already met. The sweep walks ids 1..upper in order, a few thousand requests a
night, and fetches the ones the profile DB lacks, so a grader's first request
for a user is already a local lookup.

State lives in <profiles dir>/sweep_state.json (written atomically after
every batch):
    next_id           first id not yet resolved (the cursor)
    upper             upper bound of the current pass
    completed_passes  passes that reached the bound
    nf_checked/nf_not_found   decayed counters behind the hole-rate estimate
    last_run          stats of the previous run
Ids the API called unknown go to sweep_not_found.json (30-day TTL).

Batching. A bulk request fails whole if ANY id is unknown, and a failed
batch is halved until the unknown ids are alone, so a batch of n ids with a
hole rate q costs about 1 + min(2n-1, 2*n*q*log2 n) requests. plan_batch_size
picks the n in {200,...,1} that minimises requests per id for the running
estimate of q (starting at 1 %): 200 when there are no holes, ~25-50 at 1 %,
down to 1 when most ids do not exist. The estimate is kept in the state file.
Stopping rules match the served-ids pass: first 429, request budget, runtime.
"""

import json
import math
import os
import time

from pipeline import fetch
from pipeline.validation import valid_user_id

SWEEP_TTL = 30 * 24 * 3600
STATE_FILE = "sweep_state.json"
LEDGER_FILE = "sweep_not_found.json"
DEFAULT_MAX_ID = 760_000          # p99 of graded ids is ~709k
HEADROOM = 50_000
SIZES = (200, 100, 50, 25, 12, 6, 3, 1)
PRIOR_RATE, PRIOR_WEIGHT = 0.01, 100
MAX_FAILED = 5                    # 5xx/timeouts after retries: stop the sweep


def initial_state():
    return {"next_id": 1, "upper": None, "completed_passes": 0,
            "nf_checked": 0, "nf_not_found": 0, "last_run": None}


def load_state(path):
    state = initial_state()
    try:
        with open(path) as f:
            raw = json.load(f)
        for key in state:
            if key in raw:
                state[key] = raw[key]
        if not isinstance(state["next_id"], int) or state["next_id"] < 1:
            state["next_id"] = 1
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return state


def save_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def upper_bound(max_known_id, max_id=DEFAULT_MAX_ID):
    """max(known ids) + 50,000, capped by max_id (the cap wins)."""
    return max(1, min(int(max_known_id) + HEADROOM, int(max_id)))


def hole_rate(state):
    return (state["nf_not_found"] + PRIOR_RATE * PRIOR_WEIGHT) / (state["nf_checked"] + PRIOR_WEIGHT)


def expected_requests_per_id(n, q):
    if n <= 1:
        return 1.0
    bad = min(n, n * q)                       # expected unknown ids in the batch
    split = min(2 * n - 2, 2 * bad * math.log2(n))
    return (1 + split) / n


def plan_batch_size(q):
    return min(SIZES, key=lambda n: (expected_requests_per_id(n, q), -n))


def _note(state, checked, not_found):
    state["nf_checked"] += checked
    state["nf_not_found"] += not_found
    if state["nf_checked"] > 50_000:          # Keep it responsive to drift.
        state["nf_checked"] //= 2
        state["nf_not_found"] //= 2


def next_batch(cursor, upper, size, skip):
    """Up to `size` ids from `cursor` that are not in `skip`. Returns (ids, next cursor)."""
    ids, i = [], cursor
    while i <= upper and len(ids) < size:
        if str(i) not in skip:
            ids.append(str(i))
        i += 1
    return ids, i


def sweep(directory, client, have, on_records, max_known_id, max_requests=2500,
          max_seconds=30 * 60, max_id=DEFAULT_MAX_ID, clock=time.monotonic, now=time.time):
    """
    Run one sweep session and return its summary dict. `have` (set of str ids
    already stored) is updated in place as records arrive; on_records(list)
    must persist them (append to users.jsonl) before returning. Stops, with
    the cursor saved, at the first 429, after max_requests API requests or
    max_seconds, after MAX_FAILED failed requests, or when a pass completes.
    """
    from pipeline.profiles_refresh import load_ledger   # Late: profiles_refresh imports this module.
    state_path = os.path.join(directory, STATE_FILE)
    ledger_path = os.path.join(directory, LEDGER_FILE)
    state = load_state(state_path)
    ledger = load_ledger(ledger_path, now(), ttl=SWEEP_TTL)
    upper = state["upper"] = upper_bound(max_known_id, max_id)
    out = {"cursor_before": state["next_id"], "upper": upper, "ids_checked": 0, "fetched": 0,
           "not_found": 0, "failed": 0, "requests": 0, "batch_size": 0, "stopped_reason": "done"}
    started, requests0 = clock(), client.requests

    def save(final=False):
        out["cursor_after"] = state["next_id"]
        out["requests"] = client.requests - requests0
        out["passes"] = state["completed_passes"]
        out["hole_rate"] = round(hole_rate(state), 4)
        if final:
            keys = ("cursor_before", "cursor_after", "ids_checked", "fetched", "not_found",
                    "requests", "stopped_reason")
            state["last_run"] = {k: out[k] for k in keys}
            state["last_run"]["ts"] = int(now())
        save_json(ledger_path, ledger)
        save_json(state_path, state)

    def limit():
        if client.requests - requests0 >= max_requests:
            return "budget"
        if clock() - started >= max_seconds:
            return "runtime"
        return None

    skip = _Either(have, ledger)
    reason = None
    while reason is None:
        if state["next_id"] > upper:
            state["completed_passes"] += 1
            state["next_id"] = 1
            reason = "pass_complete"          # The next run starts the new pass.
            break
        out["batch_size"] = size = plan_batch_size(hole_rate(state))
        ids, after = next_batch(state["next_id"], upper, size, skip)
        if ids:
            reason, resolved, holes = _resolve(client, ids, have, ledger, on_records, out, limit, now)
            _note(state, resolved, holes)
            if reason:
                save()                         # Cursor stays: the rest of this batch is retried.
                break
            if out["failed"] >= MAX_FAILED:
                reason = "errors"
        state["next_id"] = after
        save()
    out["stopped_reason"] = reason or "done"
    save(final=True)
    return out


class _Either:
    """Membership in either container, without copying 350k ids."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def __contains__(self, item):
        return item in self.a or item in self.b


def _resolve(client, ids, have, ledger, on_records, out, limit, now):
    """
    Fetch `ids`, halving a not-found batch down to single ids. Returns
    (stop reason or None, ids answered, ids found unknown); a stop leaves the
    unanswered rest for the next run.
    """
    work, answered, holes = [ids], 0, 0
    while work:
        reason = limit()
        if reason:
            return reason, answered, holes
        batch = work.pop()
        status, payload = client.request("user", batch)
        if status == "rate_limited":
            return "429", answered, holes
        if status == "ok":
            records = fetch.records_from_payload(payload, "user")
            if records:
                on_records(records)
            got = {str(r["user_id"]) for r in records}
            have.update(got)
            out["fetched"] += len(records)
            for uid in batch:                  # 200 but absent or rejected: unknown too.
                if uid not in got:
                    ledger[uid] = now()
                    holes += 1
                    out["not_found"] += 1
            answered += len(batch)
            out["ids_checked"] += len(batch)
        elif status == "not_found" and len(batch) > 1:
            mid = len(batch) // 2
            work += [batch[mid:], batch[:mid]]
        elif status == "not_found":
            ledger[batch[0]] = now()
            holes += 1
            answered += 1
            out["ids_checked"] += 1
            out["not_found"] += 1
        else:
            out["failed"] += 1                 # Not ledgered: tried again next pass.
    return None, answered, holes
