"""Schema reports and distribution comparisons for W5."""

import argparse
import math
from collections import Counter, defaultdict
from datetime import datetime

from pipeline.parsing import (
    parse_line,
    WatchEvent,
    RateEvent,
    AccountEvent,
    RecommendationEvent,
)
from pipeline.snapshot import (
    json_records,
    log_lines,
    file_info,
    write_json,
    service_records,
)
from pipeline.validation import (
    user_record,
    movie_record,
    recommendation_errors,
    valid_user_id,
)


class Profile:
    def __init__(self, kind):
        self.kind = kind
        self.total = self.rejected = self.affected = 0
        self.errors = Counter()
        self.features = defaultdict(Counter)
        self.start = self.end = None

    def feature(self, name, value):
        self.features[name][str(value) if value is not None else "<missing>"] += 1

    def add(self, value):
        self.total += 1
        if self.kind == "service":
            valid = (
                isinstance(value, dict)
                and value.get("route")
                in ("known", "cold_start", "cold_start_popular", "error", "invalid")
                and isinstance(value.get("recommendation_count"), int)
                and not isinstance(value.get("recommendation_count"), bool)
                and 1 <= value["recommendation_count"] <= 20
                and isinstance(value.get("model_version"), str)
            )
            if not valid:
                self.errors["service.schema"] += 1
                self.rejected += 1
                self.affected += 1
                return
            self.feature("route", value["route"])
            self.feature("model_version", value["model_version"])
            self.feature("response_length", value["recommendation_count"])
            return
        if self.kind in ("users", "movies"):
            clean, errors = (user_record if self.kind == "users" else movie_record)(
                value
            )
            self.errors.update(errors)
            self.affected += bool(errors)
            if clean is None:
                self.rejected += 1
                return
            if self.kind == "users":
                age = clean.get("age")
                self.feature("age_decade", age // 10 if age is not None else None)
                for key in ("gender", "occupation"):
                    self.feature(key, clean.get(key))
                for key in ("self_description_likes", "self_description_dislikes"):
                    self.feature(key + ".missing", not bool(clean.get(key)))
            else:
                genres = clean["genres"]
                if not genres:
                    self.feature("genre", None)
                for genre in genres:
                    self.feature("genre", genre["name"])
                cost = clean.get("cost")
                bucket = (
                    None
                    if cost is None
                    else "0"
                    if cost == 0
                    else math.floor(math.log10(cost))
                )
                self.feature("cost_log10_bucket", bucket)
                self.feature("overview.missing", not bool(clean.get("overview")))
            return
        event = parse_line(value)
        errors = []
        if event is None:
            errors = ["event.schema"]
        elif not valid_user_id(event.user_id):
            errors = ["user_id"]
        elif isinstance(event, RecommendationEvent):
            if event.status != 0 and not 100 <= event.status <= 599:
                errors.append("status")
            if not math.isfinite(event.response_time_ms):
                errors.append("latency")
            if event.status == 200:
                errors += recommendation_errors(event.results)
        self.errors.update(errors)
        self.affected += bool(errors)
        if errors:
            self.rejected += 1
            return
        ts = datetime.fromisoformat(event.timestamp)
        self.start = min(self.start, ts) if self.start else ts
        self.end = max(self.end, ts) if self.end else ts
        self.feature("event_type", type(event).__name__)
        if isinstance(event, RateEvent):
            self.feature("rating", event.rating)
        if isinstance(event, RecommendationEvent):
            self.feature("response_status", event.status)
            self.feature("response_length", len(event.results))
            self.feature("request_user_bucket", int(event.user_id) // 100000)
            self.feature(
                "latency_bucket",
                "over_600ms" if event.response_time_ms > 600 else "within_600ms",
            )
            for movie in event.results:
                self.feature("recommended_movie", movie)
        if isinstance(event, WatchEvent):
            self.feature("watched_movie", event.movie_id)
            self.feature("watch_minute", min(event.minute // 30, 10))
        # Route labels only exist in service telemetry, not the grader's Kafka log.

    def report(self):
        duration = (
            (self.end - self.start).total_seconds() if self.start and self.end else 0
        )
        return {
            "kind": self.kind,
            "records": self.total,
            "rejected": self.rejected,
            "affected": self.affected,
            "errors": dict(self.errors),
            "features": {k: dict(v) for k, v in self.features.items()},
            "event_start": self.start.isoformat() if self.start else None,
            "event_end": self.end.isoformat() if self.end else None,
            "duration_seconds": duration,
        }


# Total variation between two samples of the SAME distribution is not zero: it
# grows with the number of categories and shrinks with n (two random halves of
# one watch log, 500 per side, differ by TV 0.36 on watched_movie). A fixed
# threshold therefore false-alarms on high-cardinality features. compare()
# estimates that sampling noise with a permutation test on the count tables
# (pooled observations dealt at random into samples of the original sizes,
# which is exact if there is no drift; a plug-in multinomial would
# underestimate it because it cannot see the unobserved tail) and only flags
# drift when the observed distance clears both the threshold and the noise.
NULL_SIMULATIONS = 200
NULL_QUANTILE = 0.99
NULL_MARGIN = 0.02


def sampling_noise(a_counts, b_counts, simulations=NULL_SIMULATIONS, seed=0):
    """
    (mean, 99th percentile) of the TV distance between two samples of sizes
    sum(a_counts) and sum(b_counts) when the pooled observations are dealt
    at random between them (permutation null), i.e. what "no drift" looks
    like at these sample sizes and this cardinality.
    Deterministic for a given input (fixed seed).
    """
    import numpy as np

    na, nb = sum(a_counts.values()), sum(b_counts.values())
    keys = sorted(set(a_counts) | set(b_counts))
    pooled = np.array([a_counts.get(k, 0) + b_counts.get(k, 0) for k in keys], dtype=np.int64)
    rng = np.random.default_rng(seed)
    tvs = np.empty(simulations)
    for i in range(simulations):
        if na + nb < 10**9:     # numpy's hypergeometric sampler limit
            x = rng.multivariate_hypergeometric(pooled, na, method="marginals")
        else:                   # so large that sampling with replacement is indistinguishable
            x = rng.multinomial(na, pooled / pooled.sum())
        tvs[i] = 0.5 * np.abs(x / na - (pooled - x) / nb).sum()
    return float(tvs.mean()), float(np.quantile(tvs, NULL_QUANTILE))


def _drift_row(name, a, b, threshold, min_samples):
    """One comparison row for count dicts a (reference) and b (current)."""
    na, nb = sum(a.values()), sum(b.values())
    row = {"feature": name, "reference_n": na, "current_n": nb,
           "total_variation": None, "threshold": threshold}
    if not na or not nb:
        row["status"] = "insufficient_data"
        return row
    distance = 0.5 * sum(abs(a.get(x, 0) / na - b.get(x, 0) / nb) for x in set(a) | set(b))
    row["total_variation"] = distance
    if min(na, nb) < min_samples:
        row["status"] = "insufficient_data"
        return row
    noise_mean, noise_p99 = sampling_noise(a, b)
    row["categories"] = len(set(a) | set(b))
    row["expected_tv_if_no_drift"] = round(noise_mean, 6)
    row["noise_p99"] = round(noise_p99, 6)
    row["status"] = (
        "drift" if distance >= threshold and distance > noise_p99 + NULL_MARGIN else "ok"
    )
    return row


def compare(reference, current, threshold=0.2, min_samples=100):
    """
    Drift rows for each feature. A feature is flagged "drift" when its total
    variation distance is >= threshold AND exceeds the 99th percentile of the
    distance expected between two same-distribution samples of these sizes
    (plus NULL_MARGIN), so high-cardinality features are not flagged on
    sampling noise alone.
    """
    if reference["kind"] != current["kind"]:
        raise ValueError("reference and current kinds differ")
    if not 0 < threshold <= 1 or min_samples < 1:
        raise ValueError("invalid drift settings")
    rows = []
    for name in sorted(set(reference["features"]) | set(current["features"])):
        rows.append(_drift_row(name, reference["features"].get(name, {}),
                               current["features"].get(name, {}), threshold, min_samples))
    for key in ("rejected", "affected"):
        na, nb = reference["records"], current["records"]
        # A rate is a two-category distribution; TV equals |p_ref - p_cur|.
        row = _drift_row(
            key + "_rate",
            {"yes": reference[key], "no": na - reference[key]},
            {"yes": current[key], "no": nb - current[key]},
            threshold, min_samples)
        rows.append(row)
    return rows


def add_arguments(p):
    p.add_argument(
        "--kind", choices=["users", "movies", "kafka", "service"], required=True
    )
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--reference", help="Previous quality report for the same source")
    p.add_argument("--output", required=True)
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--min-samples", type=int, default=100)
    p.add_argument("--fail-on-drift", action="store_true")
    p.add_argument("--max-error-rate", type=float, default=1.0)


def run(args):
    import json

    if not 0 < args.threshold <= 1 or args.min_samples < 1:
        raise ValueError("invalid drift settings")
    if not 0 <= args.max_error_rate <= 1:
        raise ValueError("max-error-rate must be in [0,1]")
    profile = Profile(args.kind)
    for path in args.input:
        records = (
            log_lines([path])
            if args.kind == "kafka"
            else service_records(path)
            if args.kind == "service"
            else json_records(path)
        )
        for value in records:
            profile.add(value)
    result = profile.report()
    result["inputs"] = [file_info(p) for p in args.input]
    result["drift"] = (
        compare(
            json.load(open(args.reference)), result, args.threshold, args.min_samples
        )
        if args.reference
        else []
    )
    result["drift_status"] = (
        "not_checked_no_reference"
        if not args.reference
        else "drift"
        if any(x["status"] == "drift" for x in result["drift"])
        else "insufficient_data"
        if any(x["status"] == "insufficient_data" for x in result["drift"])
        else "ok"
    )
    result["policy"] = {
        "threshold": args.threshold,
        "min_samples": args.min_samples,
        "max_error_rate": args.max_error_rate,
    }
    write_json(args.output, result)
    if (
        not result["records"]
        or result["affected"] / result["records"] > args.max_error_rate
    ):
        raise SystemExit(2)
    if args.fail_on_drift and result["drift_status"] != "ok":
        raise SystemExit(2)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    run(p.parse_args())
