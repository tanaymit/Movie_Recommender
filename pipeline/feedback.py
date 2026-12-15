"""
Organic popularity (M4 feedback-loop mitigation).

The loop. Model B blends a popularity prior into every list (pop_weight 2.0), and the prior
counts distinct users per movie. But on 2026-11-27..12-03, 52 % of adult watch pairs started
within 60 minutes after we had recommended that movie to that user, 85.7 % for the 20 most
popular titles (6.0 % for the rest). The prior was mostly measuring our own recommendations,
and E3 showed the effect is causal: spreading exposure moved plays off the top-20 titles
(58.1 % -> 41.5 %). So each retrain made the popular titles look more popular.

The fix: interactions our recommendations caused do not count toward popularity. A (user,
movie) pair is "recommendation-attributed" if the user's first watch or rating of the movie
started within ATTRIBUTION_WINDOW_S after a request in which we recommended that movie to
that user (the request log, which records every list we served). Attributed pairs still
shape the user's own taste profile; they are only left out of the popularity counts
(Model B's prior and popular list, and the cold-start model's counts).

Computed once per split from the raw window (pipeline.split), stored in the training data
as train_data["rec_attributed"], and summarised in split_meta.json ("organic_popularity").
Needs the request log (TEAM24_REQUEST_LOG_DIR); without it the prior is unchanged and the
summary says why. TEAM24_ORGANIC_POPULARITY=0 turns it off.
"""

import glob
import json
import os
from datetime import datetime, timedelta

import pandas as pd

ATTRIBUTION_WINDOW_S = 3600
VERSION = "organic-popularity-1"


def enabled():
    return os.environ.get("TEAM24_ORGANIC_POPULARITY", "1") != "0"


def request_log_dir():
    return os.environ.get("TEAM24_REQUEST_LOG_DIR", "")


def _epoch_seconds(series):
    """Seconds since 1970 for a datetime Series, whatever its resolution (ns or us)."""
    return ((series - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype("int64")


def first_events(frames):
    """{user: {movie: first event epoch}} over the given DataFrames (timestamp, user_id, movie_id)."""
    parts = []
    for df in frames:
        if len(df):
            parts.append(pd.DataFrame({"u": df["user_id"].astype(str), "m": df["movie_id"].astype(str),
                                       "t": _epoch_seconds(pd.to_datetime(df["timestamp"]))}))
    out = {}
    if not parts:
        return out
    first = pd.concat(parts).groupby(["u", "m"])["t"].min()
    for (u, m), t in first.items():
        out.setdefault(u, {})[m] = int(t)
    return out


def _requests(log_dir, start, end):
    """(user, epoch, recs) for every logged request in [start, end) (naive UTC datetimes)."""
    days = {(start + timedelta(days=i)).strftime("%Y%m%d") for i in range((end - start).days + 2)}
    epoch0 = datetime(1970, 1, 1)
    for path in sorted(glob.glob(os.path.join(log_dir, "requests-*.jsonl"))):
        parts = os.path.basename(path).split("-")
        if len(parts) < 2 or parts[1] not in days:
            continue
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    t = datetime.fromisoformat(str(r["ts"]).replace("Z", "")[:19])
                except (ValueError, KeyError, TypeError):
                    continue
                if start <= t < end:
                    yield str(r.get("user_id")), int((t - epoch0).total_seconds()), r.get("recs") or []


def attributed_pairs(ratings, watches, log_dir, window_s=ATTRIBUTION_WINDOW_S):
    """
    (set of (user, movie) pairs whose first interaction followed our recommendation of that
    movie to that user within window_s, info dict).
    """
    firsts = first_events([ratings, watches])
    n_pairs = sum(len(d) for d in firsts.values())
    info = {"version": VERSION, "window_s": window_s, "pairs": n_pairs}
    if not n_pairs:
        return set(), {**info, "attributed": 0, "share": None, "requests_scanned": 0}
    lo = min(t for d in firsts.values() for t in d.values())
    hi = max(t for d in firsts.values() for t in d.values())
    start = datetime(1970, 1, 1) + timedelta(seconds=lo - window_s)
    end = datetime(1970, 1, 1) + timedelta(seconds=hi + 1)
    attributed, scanned = set(), 0
    for u, t, recs in _requests(log_dir, start, end):
        scanned += 1
        d = firsts.get(u)
        if not d:
            continue
        for m in recs:
            w = d.get(m)
            if w is not None and 0 < w - t <= window_s:
                attributed.add((u, m))
    return attributed, {**info, "attributed": len(attributed), "share": len(attributed) / n_pairs,
                        "requests_scanned": scanned,
                        "request_window": [start.isoformat(), end.isoformat()]}


def organic_popularity(ratings, watches):
    """
    (attributed pairs, summary) for a split's training frames, or (empty set, summary with
    the reason) when switched off or the request log is unavailable. Never raises.
    """
    if not enabled():
        return set(), {"enabled": False, "version": VERSION, "reason": "TEAM24_ORGANIC_POPULARITY=0"}
    log_dir = request_log_dir()
    if not log_dir or not os.path.isdir(log_dir):
        return set(), {"enabled": False, "version": VERSION,
                       "reason": f"no request log (TEAM24_REQUEST_LOG_DIR={log_dir!r})"}
    try:
        pairs, info = attributed_pairs(ratings, watches, log_dir)
    except Exception as exc:   # a broken log must not stop training; the prior stays as before
        return set(), {"enabled": False, "version": VERSION, "reason": f"failed: {type(exc).__name__}: {exc}"}
    print(f"Organic popularity: {info['attributed']:,} of {info['pairs']:,} training (user, movie) pairs "
          f"started within {ATTRIBUTION_WINDOW_S // 60} min after we recommended the movie "
          f"({(info['share'] or 0):.1%}); left out of popularity counts")
    return pairs, {"enabled": True, "request_log_dir": log_dir, **info}
