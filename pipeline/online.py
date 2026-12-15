"""W6: request-level Hit@20 on a frozen production movielog snapshot."""

import argparse
import json
import math
import os
import sqlite3
import heapq
import tempfile
from collections import Counter
from datetime import datetime, timedelta

from pipeline.parsing import parse_line, RecommendationEvent, WatchEvent
from pipeline.snapshot import file_info, log_lines, write_json
from pipeline.validation import recommendation_errors, valid_user_id


def timestamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is not None:
        raise ValueError("Use the timezone-naive timestamps from the course event log")
    return (dt - datetime(1970, 1, 1)).total_seconds()


# A handful of stray events far after the real stream (a bad producer clock, a
# 2099 timestamp) must not decide when observation ends: they would turn
# right-censored requests into "eligible" ones with incomplete windows.
STRAY_GAP_HOURS = 24.0     # an isolated tail event this far past the rest is stray
MAX_STRAY_EVENTS = 16      # larger tail groups are treated as real traffic


def plausible_high(top_timestamps, gap_hours=STRAY_GAP_HOURS):
    """
    Latest timestamp of the genuine stream, from the largest timestamps seen
    (sorted descending, at most MAX_STRAY_EVENTS + 1 of them).

    Events above the highest gap wider than `gap_hours` are stray, provided there
    are at most MAX_STRAY_EVENTS of them. Returns (high, stray_count).
    """
    if gap_hours is None or not top_timestamps:
        return (top_timestamps[0] if top_timestamps else None), 0
    gap = gap_hours * 3600
    cut = 0
    for i in range(min(len(top_timestamps) - 1, MAX_STRAY_EVENTS)):
        if top_timestamps[i] - top_timestamps[i + 1] > gap:
            cut = i + 1            # the highest wide gap decides; all above it is stray
    return top_timestamps[cut], cut


def evaluate(
    paths,
    window_minutes=60,
    start_minute=1,
    observation_end=None,
    request_start=None,
    server=None,
    database=None,
    stray_gap_hours=STRAY_GAP_HOURS,
    users_filter=None,
):
    """
    `users_filter`, when given, restricts the measured requests to those user
    IDs. pipeline/experiment.py passes one arm's users, so a per-variant
    Hit@20 uses exactly these attribution rules and cannot drift from the
    overall W6 number. Supersession still considers a user's other requests,
    which is right: assignment is stable per user, so they are all one arm.
    """
    if not math.isfinite(window_minutes) or window_minutes <= 0:
        raise ValueError("window must be positive")
    if not isinstance(start_minute, int) or start_minute < 0:
        raise ValueError("invalid start minute")
    if database is not None and os.path.exists(database):
        raise ValueError("database already exists")
    temp = None
    if database is None:
        temp = tempfile.TemporaryDirectory(prefix="team24-online-")
        database = os.path.join(temp.name, "events.sqlite")
    db = sqlite3.connect(database)
    stats = Counter()
    low = high = None
    top = []        # min-heap of the largest event timestamps (stray-event detection)
    try:
        db.executescript("""
          CREATE TABLE requests(uid TEXT, ts REAL, server TEXT, status INTEGER,
            recs TEXT, valid INTEGER, UNIQUE(uid,ts,server,status,recs));
          CREATE TABLE watches(uid TEXT, ts REAL, movie TEXT, UNIQUE(uid,ts,movie));
        """)
        for line in log_lines(paths):
            stats["lines"] += 1
            e = parse_line(line)
            if e is None or not valid_user_id(e.user_id):
                stats["invalid_lines"] += 1
                continue
            ts = timestamp(e.timestamp)
            low = min(low, ts) if low is not None else ts
            high = max(high, ts) if high is not None else ts
            if len(top) <= MAX_STRAY_EVENTS:
                heapq.heappush(top, ts)
            else:
                heapq.heappushpop(top, ts)
            if isinstance(e, RecommendationEvent):
                if server is not None and e.server != server:
                    continue
                valid = (
                    e.status == 200
                    and not recommendation_errors(e.results)
                    and math.isfinite(e.response_time_ms)
                    and e.response_time_ms <= 600
                )
                before = db.total_changes
                db.execute(
                    "INSERT OR IGNORE INTO requests VALUES(?,?,?,?,?,?)",
                    (
                        e.user_id,
                        ts,
                        e.server,
                        e.status,
                        json.dumps(e.results),
                        int(valid),
                    ),
                )
                stats["duplicate_requests"] += db.total_changes == before
            elif isinstance(e, WatchEvent) and e.minute == start_minute:
                before = db.total_changes
                db.execute(
                    "INSERT OR IGNORE INTO watches VALUES(?,?,?)",
                    (e.user_id, ts, e.movie_id),
                )
                stats["duplicate_watch_starts"] += db.total_changes == before
            if stats["lines"] % 100000 == 0:
                db.commit()
        db.commit()
        db.executescript(
            "CREATE INDEX req_user_time ON requests(uid,ts); CREATE INDEX watch_user_time ON watches(uid,ts);"
        )
        high, stray = plausible_high(sorted(top, reverse=True), stray_gap_hours)
        if stray:
            # Drop the stray rows so they cannot become a "next request" or
            # watch either; count them for the report.
            db.execute("DELETE FROM requests WHERE ts>?", (high,))
            db.execute("DELETE FROM watches WHERE ts>?", (high,))
            db.commit()
            stats["excluded_future_events"] = stray
        end = timestamp(observation_end) if observation_end else high
        begin = timestamp(request_start) if request_start else low
        if end is None or begin is None:
            raise ValueError("No valid events")
        if end > high:
            raise ValueError("observation end exceeds observed events")
        if begin > end:
            raise ValueError("request start is after observation end")
        horizon = window_minutes * 60
        counts = Counter(
            {
                name: 0
                for name in (
                    "requests_in_period",
                    "failed_or_invalid_requests",
                    "successful_requests",
                    "ambiguous_requests",
                    "right_censored_requests",
                    "eligible_requests",
                    "requests_with_any_watch_start",
                    "hit_requests",
                )
            }
        )
        users = set()
        hit_users = set()
        list_sizes = Counter()
        # All requests, including failed ones, supersede earlier recommendations.
        # Ambiguous simultaneous requests are excluded rather than tie-broken.
        query = """SELECT uid,ts,recs,valid,
             (SELECT MIN(q.ts) FROM requests q WHERE q.uid=r.uid AND q.ts>r.ts),
             (SELECT COUNT(*) FROM requests q WHERE q.uid=r.uid AND q.ts=r.ts)
             FROM requests r WHERE ts>=? AND ts<=? ORDER BY uid,ts"""
        for uid, ts, recs, valid, next_ts, ties in db.execute(query, (begin, end)):
            if users_filter is not None and uid not in users_filter:
                continue
            counts["requests_in_period"] += 1
            if not valid:
                counts["failed_or_invalid_requests"] += 1
                continue
            counts["successful_requests"] += 1
            if ties > 1:
                counts["ambiguous_requests"] += 1
                continue
            if ts + horizon > end:
                counts["right_censored_requests"] += 1
                continue
            counts["eligible_requests"] += 1
            users.add(uid)
            ids = set(json.loads(recs))
            list_sizes[len(ids)] += 1
            until = min(ts + horizon, next_ts) if next_ts is not None else ts + horizon
            # A watch at the exact timestamp of a newer request is ambiguous.
            watch = db.execute(
                "SELECT movie FROM watches WHERE uid=? AND ts>? AND ts<=? AND (? IS NULL OR ts<?)",
                (uid, ts, until, next_ts, next_ts),
            )
            movies = {row[0] for row in watch}
            counts["requests_with_any_watch_start"] += bool(movies)
            if ids & movies:
                counts["hit_requests"] += 1
                hit_users.add(uid)
        n = counts["eligible_requests"]
        hits = counts["hit_requests"]
        servers = [row[0] for row in db.execute("SELECT DISTINCT server FROM requests")]
        return {
            "metric": "online_hit_at_20",
            "value": hits / n if n else None,
            "counts": dict(counts),
            "eligible_users": len(users),
            "users_with_hits": len(hit_users),
            "recommendation_lengths": dict(list_sizes),
            "ingestion": dict(stats),
            "settings": {
                "window_minutes": window_minutes,
                "watch_start_minute": start_minute,
                "server_filter": server,
                "servers_observed": servers,
                "request_start": (
                    datetime(1970, 1, 1) + timedelta(seconds=begin)
                ).isoformat(),
                "observation_end": (
                    datetime(1970, 1, 1) + timedelta(seconds=end)
                ).isoformat(),
                "end_source": "explicit"
                if observation_end
                else "max_plausible_event_time",
                "stray_gap_hours": stray_gap_hours,
                "attribution": "latest request; strict later watch; stop at next request",
                "complete_window_required": True,
                "ties": "exclude",
                "users_filtered": None if users_filter is None else len(users_filter),
            },
            "segments": {"status": "not_available_without_request_time_model_route"},
            "inputs": [file_info(p) for p in paths],
            "limitations": [
                "Viewing is implicit feedback, not a causal effect or a rating.",
                "Minute-start requests are a play-start proxy; retries at different times may repeat.",
                "Snapshot completeness and deployed model version must be verified separately.",
                "Offline and online populations and labels differ; scores are not directly comparable.",
            ],
        }
    finally:
        db.close()
        if temp:
            temp.cleanup()


def add_arguments(p):
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--window-minutes", type=float, default=60)
    p.add_argument("--start-minute", type=int, default=1)
    p.add_argument("--observation-end")
    p.add_argument("--request-start")
    p.add_argument("--server")
    p.add_argument("--stray-gap-hours", type=float, default=STRAY_GAP_HOURS,
                   help="Isolated tail events this far past the rest are excluded as stray")
    p.add_argument("--database", help="New SQLite path; default temporary database")


def run(args):
    result = evaluate(
        args.input,
        args.window_minutes,
        args.start_minute,
        args.observation_end,
        args.request_start,
        args.server,
        args.database,
        args.stray_gap_hours,
    )
    write_json(args.output, result)
    print(json.dumps({"online_hit_at_20": result["value"], "counts": result["counts"]}))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    run(p.parse_args())
