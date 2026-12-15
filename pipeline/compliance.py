"""
Youth data compliance (M4 incident, 2026-11-30): data from users under 18 must not
be used to train or evaluate recommendation models.

Policy (YOUTH_POLICY): a user's events are excluded unless the User API gave an age
of at least MIN_AGE. Users with an unknown age (no profile, or no age in it) are
excluded too: we cannot show they are adults, and on 2026-11-30 they were 11 of
826,456 users in the training window.

Applied in pipeline.split.load_raw, the one reader every training/evaluation path
uses (split, all-data training, tuning, cost tuning), so train data, test data,
popularity, the cold-start model and offline evaluation are all built without
minors. Model B also keeps self-descriptions of adults only (it stores them in the
model file for the cold-start path).

The result is recorded in split_meta.json under "youth_filter" (and from there in
every bundle's provenance): counts, the users.jsonl hash, and a hash of the sorted
excluded user IDs, so an audit can check a model without us shipping the list.

TEAM24_YOUTH_FILTER=0 turns the filter off. Only the test suite does that (tests
that predate the filter use users without ages); the retrain refuses to continue
when split_meta.json does not show the filter enabled.
"""

import hashlib
import json
import os

MIN_AGE = 18
FILTER_VERSION = "youth-data-1"
YOUTH_POLICY = f"exclude users with age < {MIN_AGE} or unknown age"


class ComplianceError(RuntimeError):
    """Training data cannot be shown to be compliant (e.g. no user ages at all)."""


def enabled():
    return os.environ.get("TEAM24_YOUTH_FILTER", "1") != "0"


def is_adult(age):
    return isinstance(age, int) and not isinstance(age, bool) and age >= MIN_AGE


def load_ages(users_path):
    """{user_id (str): age or None} from users.jsonl; unreadable lines are skipped."""
    ages = {}
    with open(users_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("user_id") is not None:
                ages[str(rec["user_id"])] = rec.get("age")
    return ages


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_digest(ids):
    """sha256 of the sorted IDs, one per line: compare lists without sharing them."""
    h = hashlib.sha256()
    for i in sorted(ids, key=lambda x: (len(x), x)):
        h.update(i.encode() + b"\n")
    return h.hexdigest()


def exclude_minors(frames, users_path):
    """
    Drop every event of a user who is not a known adult from each DataFrame in
    frames ({name: df with a user_id column}). Returns (frames, info, excluded),
    excluded being the set of user IDs removed.
    """
    if not enabled():
        return frames, {"enabled": False, "policy": YOUTH_POLICY,
                        "version": FILTER_VERSION}, set()
    if not os.path.exists(users_path):
        raise ComplianceError(f"no user ages ({users_path} missing): cannot exclude minors, "
                              f"refusing to build training data")
    ages = load_ages(users_path)
    seen = set()
    for df in frames.values():
        seen.update(df["user_id"].astype(str).unique())
    minors = {u for u in seen if ages.get(u) is not None and not is_adult(ages[u])}
    unknown = {u for u in seen if not is_adult(ages.get(u)) and u not in minors}
    excluded = minors | unknown
    out, rows = {}, {}
    for name, df in frames.items():
        drop = df["user_id"].astype(str).isin(excluded)
        rows[name] = {"before": int(len(df)), "removed": int(drop.sum())}
        out[name] = df[~drop]
    info = {
        "enabled": True,
        "policy": YOUTH_POLICY,
        "version": FILTER_VERSION,
        "users_file": os.path.abspath(users_path),
        "users_file_sha256": sha256_file(users_path),
        "users_with_age": sum(1 for a in ages.values() if a is not None),
        "users_in_data": len(seen),
        "excluded_minors": len(minors),
        "excluded_unknown_age": len(unknown),
        "excluded_users_sha256": ids_digest(excluded),
        "rows": rows,
    }
    print(f"Youth filter ({YOUTH_POLICY}): removed {len(minors):,} minors and "
          f"{len(unknown):,} users of unknown age of {len(seen):,} users; "
          + ", ".join(f"{n} {r['removed']:,} of {r['before']:,} rows" for n, r in rows.items()))
    return out, info, excluded
