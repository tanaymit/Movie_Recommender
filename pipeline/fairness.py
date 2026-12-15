"""Fairness audit: online Hit@20 by protected group, from logged exposures.

Attribution is E2's (`pipeline/e2_analysis.py`), so the two are comparable: a request's
outcome window runs to min(ts + 3600, that user's next request), a hit is a play of a
title the request actually showed, and inference treats users as independent clusters
rather than requests as independent draws. Two things differ. Requests are grouped by the
requesting user's protected attributes instead of by experiment arm, and every request in
the window counts rather than only enrolled ones -- there is no randomisation here, so
this is an observational audit and the groups differ in more than the attribute measured.

Two measures, matching the two requirements in `m4_report.md`:

  R1 (recommendation service)  Hit@20 per gender and per age band, each compared against
                               the majority group, with user-cluster CIs.
  R2 (system)                  exposure concentration over titles: the share of delivered
                               slots taken by the 20 most-recommended titles, and the Gini
                               coefficient of the title-exposure distribution.

R2 reads only the request log, so it is reported even with no Kafka snapshot.
"""
import argparse
import json
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipeline.cost import load_license_costs
from pipeline.e2_analysis import compare_clusters, stamp
from pipeline.experiment import request_log_paths
from pipeline.parsing import WatchEvent, parse_line
from pipeline.snapshot import file_info, log_lines, write_json

AGE_BANDS = (("<18", 0, 17), ("18-24", 18, 24), ("25-34", 25, 34),
             ("35-44", 35, 44), ("45-54", 45, 54), ("55+", 55, 200))
# The monitoring stack calls GET /recommend/120934 every 30 s, so that id is a
# synthetic probe, not a person: ~3,662 requests in a 30 h window where the median
# real user makes 1 and the 99th percentile makes 5. monitoring/README.md says in
# as many words to filter it out of any metric computed from the request log.
#
# Leaving it in does not merely add noise. Users are the clusters here, so one
# cluster 65x larger than any other dominates the bootstrap for whichever groups
# it belongs to -- 120934 is M, age 27 -- and those groups come back with WIDER
# intervals than smaller ones, which is how this was caught.
MONITORING_PROBE_USERS = frozenset({"120934"})
REFERENCE_AGE_BAND = "25-34"
REFERENCE_GENDER = "M"
HORIZON_SECONDS = 3600


def age_band(age):
    """Band name, or None when the age is missing or not a usable integer."""
    if not isinstance(age, int) or isinstance(age, bool):
        return None
    for name, low, high in AGE_BANDS:
        if low <= age <= high:
            return name
    return None


def load_attributes(users_path):
    """user_id -> {"gender": .., "age_band": ..}; unusable values become None."""
    out = {}
    with open(users_path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            uid = r.get("user_id")
            if uid is None:
                continue
            gender = r.get("gender")
            out[str(uid)] = {
                "gender": gender if gender in ("M", "F") else None,
                "age_band": age_band(r.get("age")),
            }
    return out


def gini(values):
    """Gini coefficient of a non-negative distribution; None if it is empty."""
    a = np.sort(np.asarray([v for v in values if v > 0], dtype=float))
    if not len(a) or a.sum() == 0:
        return None
    index = np.arange(1, len(a) + 1)
    return float(2 * (index * a).sum() / (len(a) * a.sum()) - (len(a) + 1) / len(a))


def cluster_interval(rows, numerator, denominator, samples=2000, seed=24):
    """95 % CI for one group's ratio of totals, resampling users (not requests).

    compare_clusters() gives the CI of a difference between two groups; a figure of
    per-group rates needs an interval on each bar, which is this.
    """
    a = np.array([[r[numerator], r[denominator]] for r in rows], dtype=float).reshape(-1, 2)
    if len(a) < 2 or not a[:, 1].sum():
        return None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        total = a[rng.integers(len(a), size=len(a))].sum(axis=0)
        if total[1]:
            draws.append(total[0] / total[1])
    return list(map(float, np.percentile(draws, [2.5, 97.5]))) if draws else None


def concentration(counts, top_n=20):
    """Exposure concentration of a title -> slots mapping (R2's measure)."""
    total = sum(counts.values())
    if not total:
        return {"slots": 0, "distinct_titles": 0, f"top{top_n}_share": None, "gini": None}
    top = sum(c for _, c in Counter(counts).most_common(top_n))
    return {"slots": total, "distinct_titles": len(counts),
            f"top{top_n}_share": top / total, "gini": gini(counts.values())}


def _plays_from_snapshots(db, snapshots, users, begin, observed, stats):
    """Watch-session starts for users we have a request for, within the window.

    The substring test is a pre-filter, not the parser: "/1.mpg" matches minute 1 only
    (minute 171 reads "/171.mpg"), and it skips the ~99 % of watch rows that are
    continuations before any regex runs. Every surviving line is still parsed.
    """
    for line in log_lines(snapshots):
        if "/1.mpg" not in line:
            continue
        event = parse_line(line)
        if not isinstance(event, WatchEvent) or event.minute != 1:
            continue
        uid = str(event.user_id)
        if uid not in users:
            continue
        ts = stamp(event.timestamp)
        if not begin <= ts <= observed:
            continue
        db.execute("INSERT OR IGNORE INTO plays VALUES(?,?,?)", (uid, ts, event.movie_id))
        stats["plays_kept"] += 1
        if stats["plays_kept"] % 200000 == 0:
            db.commit()
    db.commit()


def audit(logs, users_path, snapshots=(), start=None, end=None, observation_end=None,
          movies=None, samples=2000, top_n=20, exclude_users=MONITORING_PROBE_USERS):
    """Hit@20 by gender and age band, plus exposure concentration, over one window.

    `exclude_users` drops synthetic traffic before anything is counted; it defaults
    to the monitoring probe. Pass an empty set to measure the raw log.
    """
    begin, finish, observed = map(stamp, (start, end, observation_end))
    if not begin < finish:
        raise ValueError("need start < end")
    if observed < finish + HORIZON_SECONDS:
        raise ValueError("need a full hour of outcomes after end")

    excluded = frozenset(str(u) for u in (exclude_users or ()))
    attributes = load_attributes(users_path)
    costs = load_license_costs(movies) if movies else {}
    stats = Counter()
    exposure = defaultdict(Counter)
    by_gender = defaultdict(lambda: defaultdict(Counter))
    by_age = defaultdict(lambda: defaultdict(Counter))
    versions, routes = Counter(), Counter()

    with tempfile.TemporaryDirectory(prefix="fairness-") as tmp:
        db = sqlite3.connect(str(Path(tmp) / "events.sqlite"))
        db.executescript(
            """CREATE TABLE requests(id TEXT PRIMARY KEY,uid TEXT,ts REAL,recs TEXT,measured INT);
               CREATE TABLE plays(uid TEXT,ts REAL,movie TEXT,UNIQUE(uid,ts,movie));"""
        )
        for path in request_log_paths(logs):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        ts = stamp(r["ts"])
                        if not begin <= ts <= observed:
                            stats["requests_outside_window"] += 1
                            continue
                        if str(r["user_id"]) in excluded:
                            stats["probe_requests_excluded"] += 1
                            continue
                        recs = r["recs"]
                        measured = int(ts <= finish)
                        db.execute(
                            "INSERT OR IGNORE INTO requests VALUES(?,?,?,?,?)",
                            (r["request_id"], str(r["user_id"]), ts, json.dumps(recs), measured),
                        )
                        if measured:
                            versions[r.get("model_version")] += 1
                            routes[r.get("route")] += 1
                            who = attributes.get(str(r["user_id"]), {})
                            exposure["all"].update(recs)
                            if who.get("gender"):
                                exposure[f"gender={who['gender']}"].update(recs)
                            if who.get("age_band"):
                                exposure[f"age={who['age_band']}"].update(recs)
                    except (ValueError, KeyError, TypeError):
                        stats["invalid_request_rows"] += 1
            db.commit()

        known = {row[0] for row in db.execute("SELECT DISTINCT uid FROM requests")}
        stats["users_with_requests"] = len(known)
        if snapshots:
            _plays_from_snapshots(db, snapshots, known, begin, observed, stats)
        db.executescript(
            "CREATE INDEX p_idx ON plays(uid,ts); CREATE INDEX req_idx ON requests(uid,ts);"
        )

        query = """SELECT uid,ts,recs,measured,
                   LEAD(ts) OVER(PARTITION BY uid ORDER BY ts),
                   COUNT(*) OVER(PARTITION BY uid,ts) FROM requests ORDER BY uid,ts"""
        for uid, ts, recs, measured, next_ts, ties in db.execute(query):
            if not measured:
                continue
            if ties != 1:
                stats["ambiguous_requests"] += 1
                continue
            who = attributes.get(uid)
            if who is None:
                stats["requests_without_attributes"] += 1
                continue
            until = min(ts + HORIZON_SECONDS, next_ts) if next_ts is not None else ts + HORIZON_SECONDS
            shown = set(json.loads(recs))
            outcome = Counter(requests=1)
            hits = 0
            for _, movie in db.execute(
                "SELECT ts,movie FROM plays WHERE uid=? AND ts>? AND ts<=?", (uid, ts, until)
            ):
                if movie not in shown:
                    continue
                hits = 1
                outcome["plays"] += 1
                if movie in costs:
                    outcome["cost_sum"] += costs[movie]
                    outcome["priced_plays"] += 1
            outcome["hits"] = hits
            if who["gender"]:
                by_gender[who["gender"]][uid].update(outcome)
            else:
                stats["requests_without_gender"] += 1
            if who["age_band"]:
                by_age[who["age_band"]][uid].update(outcome)
            else:
                stats["requests_without_age"] += 1
        db.close()

    def summarise(groups):
        out = {}
        for name, rows in groups.items():
            totals = sum(rows.values(), Counter())
            requests = totals["requests"]
            out[name] = {
                "users": len(rows),
                "requests": requests,
                "hits": totals["hits"],
                "hit_at_20": totals["hits"] / requests if requests else None,
                "ci95": cluster_interval(list(rows.values()), "hits", "requests", samples),
                "plays": totals["plays"],
            }
        return out

    gender_pair = None
    if REFERENCE_GENDER in by_gender and "F" in by_gender:
        gender_pair = compare_clusters(by_gender, "hits", "requests", samples,
                                       arms=(REFERENCE_GENDER, "F"))
    age_pairs = {}
    for name, _, _ in AGE_BANDS:
        if name == REFERENCE_AGE_BAND or name not in by_age or REFERENCE_AGE_BAND not in by_age:
            continue
        age_pairs[f"{name} vs {REFERENCE_AGE_BAND}"] = compare_clusters(
            by_age, "hits", "requests", samples, arms=(REFERENCE_AGE_BAND, name)
        )

    cost_pair = None
    if costs and gender_pair:
        cost_pair = compare_clusters(by_gender, "cost_sum", "priced_plays", samples,
                                     arms=(REFERENCE_GENDER, "F"))

    return {
        "window": {"start": start, "end": end, "observation_end": observation_end},
        "model_versions": dict(versions.most_common()),
        "routes": dict(routes.most_common()),
        "r1_hit_at_20": {
            "per_gender": summarise(by_gender),
            "per_age_band": summarise(by_age),
            "gender_F_vs_M": gender_pair,
            "age_vs_reference": age_pairs,
        },
        "r1_license_cost_per_play": {"gender_F_vs_M": cost_pair} if cost_pair else {},
        "r2_exposure_concentration": {
            name: concentration(counts, top_n) for name, counts in sorted(exposure.items())
        },
        "excluded_users": sorted(excluded),
        "stats": dict(stats),
        "inputs": [file_info(p) for p in snapshots],
        "method": (
            "Logged exposures; latest-request attribution; 60 min outcome horizon; a hit is a "
            "play of a shown title; users are independent clusters (delta SE + bootstrap CI). "
            "Groups come from the User API snapshot in data/raw/users.jsonl."
        ),
        "limitations": [
            "Synthetic monitoring traffic (user " + ", ".join(sorted(excluded)) + ") is excluded; "
            "it is a 30 s probe, not a person, and as one cluster it would dominate the "
            "bootstrap for the groups it belongs to." if excluded else
            "No users were excluded: synthetic monitoring traffic is still in these numbers.",
            "Observational, not randomised: groups differ in more than the attribute compared, "
            "so a gap is a disparity to act on, not a causal effect of the attribute.",
            "Requires verified Kafka coverage through observation_end.",
            "Request log records app responses; edge-served fallback requests never reach the app.",
            "Age and gender are self-reported to the User API and are missing for some users; "
            "those requests are counted in stats and excluded from that grouping.",
            "Under-18 users are excluded from training by pipeline/compliance.py, so their band "
            "measures the cold-start path rather than the personalised model.",
        ],
    }


def add_arguments(p):
    p.add_argument("--request-log", nargs="+", required=True)
    p.add_argument("--users", required=True, help="users.jsonl from the User API")
    p.add_argument("--snapshot", nargs="*", default=[], help="Kafka snapshot(s) for outcomes")
    p.add_argument("--movies", help="movies.jsonl, to price plays")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--observation-end", required=True)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--exclude-user", action="append", default=[],
                   help="extra user id to drop as synthetic (repeatable)")
    p.add_argument("--include-probe-users", action="store_true",
                   help="do NOT drop the monitoring probe (measures the raw log)")
    p.add_argument("--output", help="write the result as JSON here")


def run(args):
    exclude = set(args.exclude_user)
    if not args.include_probe_users:
        exclude |= MONITORING_PROBE_USERS
    result = audit(
        args.request_log, args.users, args.snapshot, args.start, args.end,
        args.observation_end, args.movies, args.samples, exclude_users=exclude,
    )
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    run(p.parse_args())
