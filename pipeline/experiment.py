"""
X3 analysis: per-variant online outcomes, with confidence in the difference.

Two inputs, and the split between them is the point:

  the request log   serving/request_log.py, one JSON row per answered request.
                    This is the only record of *which arm a user was served*,
                    because the public Kafka log carries no variant.
  a Kafka snapshot   pipeline/telemetry.py, the frozen event stream. This is
                    where the outcomes live: watch starts and ratings.

Enrolment comes from the request log rather than by recomputing the hash.
Assignment is a pure function, so recomputing would look equivalent -- but it
would silently include users who were never actually enrolled (a `cold`-scoped
experiment only enrols users the model had not seen *at serving time*, which
is not reproducible offline) and users served while the experiment was off.
The log says what really happened; the hash only says what should have.

Outcomes:

  hit_at_20   whether the user started watching anything from the list we gave
              them, inside the window. Computed by pipeline/online.evaluate
              with a users_filter, so it uses exactly the W6 attribution rules
              and cannot drift from the headline number.
  rating      ratings left by enrolled users on movies we had recommended to
              them during the experiment. Satisfaction, not engagement.
  cost        licence cost of recommended-and-watched movies, per play. E2's
              primary outcome; reported here for both arms whatever the
              experiment, because a quality win that doubles cost is not a win.

Tests: a two-proportion z-test for the hit rate (a binary outcome) and
Mann-Whitney U for ratings and cost (skewed and bounded, so a t-test's
normality assumption does not hold), plus bootstrap intervals for the
difference in means. The z-test is implemented here rather than taken from
scipy so the whole primary test is inspectable and unit-testable.

    python -m pipeline experiment --request-log <dir> --snapshot <snap.jsonl.gz> \
        --output results.json

Fixed horizon. Shares and duration are set before a run and read once at the
end; stopping as soon as a p-value dips below 0.05 inflates the false-positive
rate badly, so this tool deliberately offers no "is it significant yet" mode.
"""

import argparse
import glob
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict

from pipeline import online
from pipeline.cost import load_license_costs
from pipeline.parsing import RateEvent, RecommendationEvent, WatchEvent, parse_line
from pipeline.snapshot import file_info, log_lines, write_json
from pipeline.validation import valid_user_id

# A rating this far after the recommendation is not plausibly about it.
DEFAULT_RATING_WINDOW_HOURS = 24.0
DEFAULT_WINDOW_MINUTES = 60.0
BOOTSTRAP_SAMPLES = 10_000


# --------------------------------------------------------------- enrolment

def request_log_paths(target):
    """Every .jsonl file for a directory, or the paths given as-is."""
    if isinstance(target, (list, tuple)):
        paths = []
        for item in target:
            paths.extend(request_log_paths(item))
        return paths
    if os.path.isdir(target):
        # One file per process per day, so a reader always globs.
        return sorted(glob.glob(os.path.join(target, "*.jsonl")))
    return [target]


def enrolment(target, experiment=None):
    """
    (experiment name, {user_id: variant}, stats) from the request log.

    A user who appears in two arms is dropped, not tie-broken: it means the
    salt or the variant shares changed mid-run, and keeping them would bias
    whichever arm they landed in last.
    """
    paths = request_log_paths(target)
    if not paths:
        raise ValueError(f"no request-log files found in {target!r}")
    seen = defaultdict(set)
    names = Counter()
    stats = Counter()
    first = last = None
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                stats["rows"] += 1
                try:
                    row = json.loads(line)
                except ValueError:
                    stats["unparsable_rows"] += 1
                    continue
                name, variant, uid = row.get("experiment"), row.get("variant"), row.get("user_id")
                if not name or not variant:
                    stats["rows_not_enrolled"] += 1
                    continue
                if experiment is not None and name != experiment:
                    stats["rows_other_experiment"] += 1
                    continue
                if not valid_user_id(str(uid or "")):
                    stats["rows_without_a_user"] += 1
                    continue
                names[name] += 1
                seen[str(uid)].add(variant)
                ts = row.get("ts")
                if ts:
                    first = ts if first is None or ts < first else first
                    last = ts if last is None or ts > last else last
    if not names:
        raise ValueError("no enrolled rows in the request log: was an experiment configured?")
    if experiment is None and len(names) > 1:
        raise ValueError(f"several experiments in the log ({', '.join(sorted(names))}); "
                         "pass --experiment to pick one")
    name = experiment or next(iter(names))
    assignment = {}
    for uid, variants in seen.items():
        if len(variants) == 1:
            assignment[uid] = next(iter(variants))
        else:
            stats["users_in_several_arms_dropped"] += 1
    stats["enrolled_rows"] = names[name]
    stats["enrolled_users"] = len(assignment)
    return name, assignment, {"counts": dict(stats), "first_row": first, "last_row": last,
                              "files": [os.path.basename(p) for p in paths]}


# ------------------------------------------------------------------- stats

def _normal_two_sided(z):
    """Two-sided p-value for a standard normal score, without scipy."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def two_proportion_test(hits_a, n_a, hits_b, n_b, label_a="a", label_b="b"):
    """
    Treatment-minus-control difference in rates, 95% CI, z and p.

    Pooled standard error for the test (the null is that both arms share one
    rate); unpooled for the interval, which is the usual pairing.
    """
    out = {
        label_a: {"hits": hits_a, "n": n_a, "rate": hits_a / n_a if n_a else None},
        label_b: {"hits": hits_b, "n": n_b, "rate": hits_b / n_b if n_b else None},
    }
    if not n_a or not n_b:
        return {**out, "difference": None, "note": "an arm has no eligible requests"}
    p_a, p_b = hits_a / n_a, hits_b / n_b
    diff = p_b - p_a
    pooled = (hits_a + hits_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    se_unpooled = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z = diff / se_pooled if se_pooled else 0.0
    return {
        **out,
        "difference": diff,
        "relative_difference": (diff / p_a) if p_a else None,
        "ci95": [diff - 1.96 * se_unpooled, diff + 1.96 * se_unpooled],
        "z": z,
        "p_value": _normal_two_sided(z),
        "test": "two-proportion z-test, two-sided; pooled SE for z, unpooled for the CI",
    }


def mann_whitney(a, b):
    """Rank test on two samples; None when either is empty."""
    if not a or not b:
        return {"note": "an arm has no observations", "p_value": None}
    from scipy.stats import mannwhitneyu
    stat, p = mannwhitneyu(a, b, alternative="two-sided")
    return {"u": float(stat), "p_value": float(p),
            "test": "Mann-Whitney U, two-sided (ratings and costs are skewed and bounded, "
                    "so a t-test's normality assumption does not hold)"}


#  Resampling budget, in array elements. A (samples x n) draw is built for
#  each arm, so the naive version needs samples*n*8 bytes: 1.5 GB for an arm
#  of 20k observations, and a 24 h run over 15-20k requests/hour produces
#  five-figure arms routinely. The analysis also runs on the production VM,
#  beside the live service, so it resamples in chunks of this many elements
#  (~32 MB) however large the arms are.
BOOTSTRAP_CHUNK_ELEMENTS = 4_000_000


def bootstrap_mean_difference(a, b, samples=BOOTSTRAP_SAMPLES, seed=0):
    """
    Percentile CI for mean(b) - mean(a); None when either arm is empty.

    Deterministic for a given seed and pair of sample sizes. The chunk size is
    derived from those sizes, so it is not a hidden source of variation -- but
    changing the arms' sizes changes the draw sequence, as it would anyway.
    """
    if not a or not b:
        return None
    import numpy as np
    rng = np.random.default_rng(seed)
    arr_a, arr_b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    widest = max(arr_a.size, arr_b.size)
    per_chunk = max(1, min(samples, BOOTSTRAP_CHUNK_ELEMENTS // widest))
    means = np.empty(samples, dtype=float)
    done = 0
    while done < samples:
        take = min(per_chunk, samples - done)
        means[done:done + take] = (rng.choice(arr_b, (take, arr_b.size)).mean(axis=1)
                                   - rng.choice(arr_a, (take, arr_a.size)).mean(axis=1))
        done += take
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean_difference": float(arr_b.mean() - arr_a.mean()),
            "ci95": [float(low), float(high)], "samples": samples, "seed": seed}


def describe(values):
    """
    Summary of one arm's observations. The keys are the same whether or not
    there are any: an empty arm is the case a report script is least likely to
    have exercised, so it must not also be the case with a different schema.
    """
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    ordered = sorted(values)
    n = len(ordered)
    return {"n": n, "mean": sum(ordered) / n,
            "median": ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2,
            "min": ordered[0], "max": ordered[-1]}


# ---------------------------------------------------- secondary outcomes

def secondary_outcomes(paths, assignment, rating_window_hours=DEFAULT_RATING_WINDOW_HOURS,
                       movies_path=None, database=None):
    """
    Per-arm ratings and licence costs for movies we recommended, keyed by arm.

    Attribution is deliberately looser than the hit rate's: a rating or a play
    counts when the movie appeared in ANY list we gave that user during the
    experiment and the event follows that list within the window. Ratings are
    sparse, so the hit rate's "latest request only" rule would discard most of
    them; the looser rule is stated here and in docs/m3/experiment_e1.md
    rather than hidden.
    """
    temp = None
    if database is None:
        temp = tempfile.TemporaryDirectory(prefix="team24-experiment-")
        database = os.path.join(temp.name, "events.sqlite")
    db = sqlite3.connect(database)
    costs = load_license_costs(movies_path) if movies_path is not False else {}
    stats = Counter()
    try:
        db.executescript("""
          CREATE TABLE shown(uid TEXT, ts REAL, movie TEXT, UNIQUE(uid,ts,movie));
          CREATE TABLE rated(uid TEXT, ts REAL, movie TEXT, rating REAL, UNIQUE(uid,ts,movie));
          CREATE TABLE played(uid TEXT, ts REAL, movie TEXT, UNIQUE(uid,ts,movie));
        """)
        for line in log_lines(paths):
            stats["lines"] += 1
            event = parse_line(line)
            if event is None:
                continue
            uid = str(event.user_id)
            if uid not in assignment:
                continue
            ts = online.timestamp(event.timestamp)
            if isinstance(event, RecommendationEvent):
                if event.status != 200:
                    continue
                for movie in event.results:
                    db.execute("INSERT OR IGNORE INTO shown VALUES(?,?,?)", (uid, ts, movie))
            elif isinstance(event, RateEvent):
                db.execute("INSERT OR IGNORE INTO rated VALUES(?,?,?,?)",
                           (uid, ts, event.movie_id, float(event.rating)))
            elif isinstance(event, WatchEvent) and event.minute == 1:
                db.execute("INSERT OR IGNORE INTO played VALUES(?,?,?)",
                           (uid, ts, event.movie_id))
            if stats["lines"] % 100_000 == 0:
                db.commit()
        db.commit()
        db.executescript("CREATE INDEX shown_key ON shown(uid,movie,ts);")
        horizon = rating_window_hours * 3600

        def after_a_recommendation(table):
            """Rows whose movie we had shown that user within the window before."""
            return db.execute(f"""
                SELECT t.uid, t.movie, {'t.rating' if table == 'rated' else '0'}
                FROM {table} t
                WHERE EXISTS (SELECT 1 FROM shown s
                              WHERE s.uid=t.uid AND s.movie=t.movie
                                AND s.ts<=t.ts AND t.ts-s.ts<=?)""", (horizon,))

        ratings = defaultdict(list)
        for uid, _movie, rating in after_a_recommendation("rated"):
            ratings[assignment[uid]].append(rating)
            stats["attributed_ratings"] += 1
        play_costs = defaultdict(list)
        for uid, movie, _ in after_a_recommendation("played"):
            stats["attributed_plays"] += 1
            if movie in costs:
                play_costs[assignment[uid]].append(costs[movie])
            else:
                stats["plays_without_a_price"] += 1
        return {"ratings": dict(ratings), "play_costs": dict(play_costs),
                "counts": dict(stats), "rating_window_hours": rating_window_hours,
                "priced_movies": len(costs)}
    finally:
        db.close()
        if temp:
            temp.cleanup()


# ------------------------------------------------------------------ report

def analyse(request_log, snapshot, experiment=None, control=None,
            window_minutes=DEFAULT_WINDOW_MINUTES,
            rating_window_hours=DEFAULT_RATING_WINDOW_HOURS,
            movies_path=None, observation_end=None, request_start=None):
    name, assignment, log_stats = enrolment(request_log, experiment)
    arms = sorted(set(assignment.values()))
    if len(arms) < 2:
        raise ValueError(f"experiment {name!r} has only the arm {arms}; nothing to compare")
    if control is None:
        # The control is the arm the serving path treats as the baseline, or
        # else the conventionally named one. Stated explicitly in the output
        # so a reader never has to guess the sign of the difference.
        for candidate in ("no_self_description", "control", "baseline"):
            if candidate in arms:
                control = candidate
                break
    if control not in arms:
        raise ValueError(f"control arm {control!r} is not one of {arms}; pass --control")
    treatments = [a for a in arms if a != control]

    by_arm = {}
    for arm in arms:
        users = {uid for uid, variant in assignment.items() if variant == arm}
        by_arm[arm] = {
            "users_enrolled": len(users),
            "hit": online.evaluate(snapshot, window_minutes=window_minutes,
                                   observation_end=observation_end,
                                   request_start=request_start, users_filter=users),
        }
    secondary = secondary_outcomes(snapshot, assignment,
                                   rating_window_hours=rating_window_hours,
                                   movies_path=movies_path)

    def eligible(arm):
        counts = by_arm[arm]["hit"]["counts"]
        return counts["hit_requests"], counts["eligible_requests"]

    comparisons = {}
    for arm in treatments:
        hits_c, n_c = eligible(control)
        hits_t, n_t = eligible(arm)
        ratings_c = secondary["ratings"].get(control, [])
        ratings_t = secondary["ratings"].get(arm, [])
        costs_c = secondary["play_costs"].get(control, [])
        costs_t = secondary["play_costs"].get(arm, [])
        comparisons[f"{arm}_vs_{control}"] = {
            "hit_at_20": two_proportion_test(hits_c, n_c, hits_t, n_t, control, arm),
            "rating": {control: describe(ratings_c), arm: describe(ratings_t),
                       "mann_whitney": mann_whitney(ratings_c, ratings_t),
                       "bootstrap": bootstrap_mean_difference(ratings_c, ratings_t)},
            "license_cost_per_play": {control: describe(costs_c), arm: describe(costs_t),
                                      "mann_whitney": mann_whitney(costs_c, costs_t),
                                      "bootstrap": bootstrap_mean_difference(costs_c, costs_t)},
        }
    return {
        "experiment": name,
        "control": control,
        "treatments": treatments,
        "arms": {arm: {"users_enrolled": data["users_enrolled"],
                       "eligible_requests": data["hit"]["counts"]["eligible_requests"],
                       "hit_requests": data["hit"]["counts"]["hit_requests"],
                       "hit_at_20": data["hit"]["value"]}
                 for arm, data in by_arm.items()},
        "comparisons": comparisons,
        "per_arm_detail": by_arm,
        "secondary_counts": secondary["counts"],
        "request_log": log_stats,
        "settings": {
            "window_minutes": window_minutes,
            "rating_window_hours": rating_window_hours,
            "analysis": "intention-to-treat: a user is counted in the arm they were "
                        "assigned, including requests where the treatment could not be "
                        "applied (for example a profile that never arrived)",
            "stopping_rule": "fixed horizon; this tool has no interim-significance mode",
            "priced_movies": secondary["priced_movies"],
        },
        "inputs": [file_info(p) for p in
                   ([snapshot] if isinstance(snapshot, str) else list(snapshot))],
        "limitations": [
            "Watch starts are implicit feedback, not a causal measure of satisfaction.",
            "Ratings are sparse and self-selected; absence is not dissatisfaction.",
            "Requests the nginx edge answered itself never reach the request log, so "
            "enrolment slightly under-counts when the service is busiest.",
            "Licence costs come from the cached Movie API; unpriced plays are excluded "
            "rather than treated as free.",
        ],
    }


def format_report(result):
    """A plain-text summary; this is what the report screenshots."""
    lines = [f"Experiment: {result['experiment']}   (control = {result['control']})", ""]
    lines.append(f"{'arm':<24}{'users':>9}{'eligible':>10}{'hits':>8}{'Hit@20':>9}")
    for arm, data in sorted(result["arms"].items()):
        rate = data["hit_at_20"]
        lines.append(f"{arm:<24}{data['users_enrolled']:>9}{data['eligible_requests']:>10}"
                     f"{data['hit_requests']:>8}{(f'{rate:.4f}' if rate is not None else 'n/a'):>9}")
    for pair, cmp in sorted(result["comparisons"].items()):
        hit = cmp["hit_at_20"]
        lines += ["", f"--- {pair} ---"]
        if hit.get("difference") is None:
            lines.append(f"  Hit@20: {hit.get('note', 'not computable')}")
        else:
            ci = hit["ci95"]
            rel = hit["relative_difference"]
            lines.append(f"  Hit@20 difference {hit['difference']:+.4f} "
                         f"(95% CI {ci[0]:+.4f} to {ci[1]:+.4f}), "
                         f"{'' if rel is None else f'{rel:+.1%} relative, '}"
                         f"z={hit['z']:.2f}, p={hit['p_value']:.4g}")
            lines.append("  significant at 5%: "
                         + ("yes" if hit["p_value"] < 0.05 else "no"))
        for key, unit in (("rating", ""), ("license_cost_per_play", " USD")):
            block = cmp[key]
            arms = [a for a in block if a not in ("mann_whitney", "bootstrap")]
            shown = ", ".join(
                f"{a}: n={block[a]['n']}"
                + ("" if block[a]["mean"] is None else f" mean={block[a]['mean']:.4f}{unit}")
                for a in sorted(arms))
            lines.append(f"  {key}: {shown}")
            boot, mw = block["bootstrap"], block["mann_whitney"]
            if boot is not None:
                lines.append(f"    mean difference {boot['mean_difference']:+.4f}{unit} "
                             f"(bootstrap 95% CI {boot['ci95'][0]:+.4f} to "
                             f"{boot['ci95'][1]:+.4f}), Mann-Whitney p={mw['p_value']:.4g}")
            else:
                lines.append(f"    {mw.get('note', 'not computable')}")
    lines += ["", "Fixed horizon; intention-to-treat. See docs/m3/experiment_e1.md."]
    return "\n".join(lines)


def add_arguments(p):
    p.add_argument("--request-log", nargs="+", required=True,
                   help="Request-log directory (globs *.jsonl) or explicit files")
    p.add_argument("--snapshot", nargs="+", required=True,
                   help="Frozen Kafka snapshot(s) from `pipeline telemetry`")
    p.add_argument("--output", help="Write the full JSON result here")
    p.add_argument("--experiment", help="Required only when the log holds several")
    p.add_argument("--control", help="Control arm name (default: the baseline arm)")
    p.add_argument("--window-minutes", type=float, default=DEFAULT_WINDOW_MINUTES)
    p.add_argument("--rating-window-hours", type=float, default=DEFAULT_RATING_WINDOW_HOURS)
    p.add_argument("--movies", dest="movies_path",
                   help="movies.jsonl for licence costs (default: the cached raw file)")
    p.add_argument("--observation-end")
    p.add_argument("--request-start")


def run(args):
    result = analyse(
        args.request_log, args.snapshot, experiment=args.experiment, control=args.control,
        window_minutes=args.window_minutes, rating_window_hours=args.rating_window_hours,
        movies_path=args.movies_path, observation_end=args.observation_end,
        request_start=args.request_start)
    print(format_report(result))
    if args.output:
        write_json(args.output, result)
        print(f"\nfull result: {args.output}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
