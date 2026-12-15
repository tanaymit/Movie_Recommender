#!/usr/bin/env python3
"""
Verify a running recommendation service over HTTP (stdlib only).

Used by scripts/deploy_service.sh and scripts/deploy_docker.sh after a
(re)start, and runnable by hand against a remote container. It checks the
process that is answering right now, via /health, instead of grepping an
append-only log (C6). Exits non-zero with a reason on the first failure.

    python3 deploy/verify_service.py --url http://127.0.0.1:8083 \\
        --users 80796 9 --expect-model "Model B" --require-cold-start \\
        --latency-requests 200

Checks, in order:
  1. /health answers JSON within --wait seconds; status ok; optional model
     name, version and loaded_at (proves this deploy, not an older process)
  2. known users get 1-20 unique, whitespace-free IDs, and not all the same
     list (catches the silent fallback to a fixed popular list)
  3. an unknown (never-trained) user gets exactly 20 IDs (cold start / backfill)
  4. invalid IDs still get HTTP 200 and a well-formed list
  5. optional: p50/p95 latency over a mix of known, unknown and invalid users
"""

import argparse
import json
import pickle
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

INVALID_IDS = ["abc", "-1", "0", "12345678901234567890", "1%3Bdrop", "%20"]
DEADLINE_MS = 600


class CheckFailed(Exception):
    pass


def get(url, timeout=5.0):
    """Return (status, body, latency_ms); never raises on HTTP errors."""
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            status, body = response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        status, body = err.code, err.read().decode("utf-8", "replace")
    except OSError:
        status, body = 0, ""  # Refused, reset or timed out.
    return status, body, (time.perf_counter() - start) * 1000


def parse_list(user, status, body):
    if status != 200:
        raise CheckFailed(f"/recommend/{user}: HTTP {status}")
    ids = body.split(",")
    if not 1 <= len(ids) <= 20:
        raise CheckFailed(f"/recommend/{user}: expected 1-20 items, got {len(ids)}")
    if any(c.isspace() for c in body) or not all(ids):
        raise CheckFailed(f"/recommend/{user}: whitespace or empty items in body")
    if len(set(ids)) != len(ids):
        raise CheckFailed(f"/recommend/{user}: duplicate items")
    return ids


def wait_for_health(base, wait):
    deadline = time.monotonic() + wait
    last = "no answer"
    while time.monotonic() < deadline:
        try:
            status, body, _ = get(f"{base}/health", timeout=2)
            if status == 200:
                return json.loads(body)
            last = f"HTTP {status}"
        except (OSError, ValueError) as err:
            last = str(err)
        time.sleep(0.25)
    raise CheckFailed(f"/health not ready after {wait}s ({last})")


def check_health(info, args):
    if info.get("status") != "ok":
        raise CheckFailed(f"/health status {info.get('status')!r}: {info.get('error')}")
    if args.expect_model and args.expect_model not in str(info.get("model")):
        raise CheckFailed(f"/health model {info.get('model')!r} lacks {args.expect_model!r}")
    if args.expect_version and info.get("model_version") != args.expect_version:
        raise CheckFailed(f"/health version {info.get('model_version')!r} != {args.expect_version!r}")
    if args.since and str(info.get("loaded_at", "")) < args.since:
        raise CheckFailed(f"/health loaded_at {info.get('loaded_at')} is before this deploy "
                          f"({args.since}): an old process is answering")
    cold = info.get("cold_start") or {}
    if args.require_cold_start and not (cold.get("enabled") and cold.get("online_profiles")):
        raise CheckFailed(f"cold start not loaded with live User API lookups: {cold}")


def users_from_train(path, n=3):
    """The n users with the most training interactions (stable across runs)."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    counts = Counter(str(u) for key in ("ratings", "watches") for u, _, _ in data.get(key, []))
    return [u for u, _ in counts.most_common(n)]


def measure(base, users, n, seed=0):
    """Latency over n requests: 60% known, 25% unknown, 15% invalid IDs."""
    rng = random.Random(seed)
    latencies, failures = [], 0
    for i in range(n):
        roll = rng.random()
        if roll < 0.60:
            uid = rng.choice(users)
        elif roll < 0.85:
            uid = str(rng.randint(5_000_000, 9_999_999_999))
        else:
            uid = rng.choice(INVALID_IDS)
        status, body, ms = get(f"{base}/recommend/{uid}")
        latencies.append(ms)
        failures += status != 200 or not body
    latencies.sort()
    pct = lambda p: latencies[min(len(latencies) - 1, int(round(p / 100 * (len(latencies) - 1))))]
    return {"requests": n, "non_200_or_empty": failures, "p50_ms": round(statistics.median(latencies), 2),
            "p95_ms": round(pct(95), 2), "p99_ms": round(pct(99), 2), "max_ms": round(latencies[-1], 2)}


def run(args):
    base = args.url.rstrip("/")
    info = wait_for_health(base, args.wait)
    check_health(info, args)
    print(f"    health: {json.dumps(info, sort_keys=True)}")
    if args.health_only:
        return {"health": info}

    users = list(args.users or [])
    if not users and args.train_data:
        users = users_from_train(args.train_data)
    if len(users) < 2:
        raise CheckFailed("need at least two known users (--users or --train-data)")
    lists = {u: tuple(parse_list(u, *get(f"{base}/recommend/{u}")[:2])) for u in users}
    if len(set(lists.values())) == 1:
        raise CheckFailed(f"known users {users} all received an IDENTICAL list: the service is "
                          "serving its fallback, so the model artifact did not load")
    print(f"    personalization: OK ({len(set(lists.values()))} distinct lists for {len(users)} users)")

    unknown = str(9_999_999_000 + random.randint(0, 999))
    ids = parse_list(unknown, *get(f"{base}/recommend/{unknown}")[:2])
    if len(ids) != 20:
        raise CheckFailed(f"unknown user {unknown}: expected 20 items, got {len(ids)}")
    print(f"    unknown user: OK (20 items)")

    for bad in INVALID_IDS:
        parse_list(bad, *get(f"{base}/recommend/{bad}")[:2])
    print(f"    invalid ids: OK ({len(INVALID_IDS)} answered 200 with a well-formed list)")

    result = {"health": info, "known_users": users}
    if args.latency_requests:
        stats = measure(base, users, args.latency_requests)
        result["latency"] = stats
        print(f"    latency: {json.dumps(stats)}")
        if stats["non_200_or_empty"] or stats["p95_ms"] >= DEADLINE_MS:
            raise CheckFailed(f"latency check failed: {stats}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="base URL, e.g. http://127.0.0.1:8083")
    parser.add_argument("--users", nargs="*", help="known user IDs (at least two)")
    parser.add_argument("--train-data", help="train_data.pkl to pick known users from")
    parser.add_argument("--expect-model", help="substring of /health 'model', e.g. 'Model B'")
    parser.add_argument("--expect-version", help="exact /health 'model_version'")
    parser.add_argument("--since", help="ISO UTC time; /health loaded_at must not be earlier")
    parser.add_argument("--require-cold-start", action="store_true")
    parser.add_argument("--health-only", action="store_true", help="stop after the /health checks")
    parser.add_argument("--wait", type=int, default=120, help="seconds to wait for /health")
    parser.add_argument("--latency-requests", type=int, default=0)
    parser.add_argument("--json-out", help="write the result JSON here")
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (CheckFailed, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
