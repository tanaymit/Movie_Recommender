"""
Split step: raw ratings + watches -> time-based train/test split.

    python -m pipeline split [--test-ratio 0.2] [--since 2026-10-01] [--test-rule m1|unseen]

Rules common to both test rules:
- One cutoff for both streams: the (1 - test_ratio) quantile of rating times.
- Train = ratings and watch minutes strictly before the cutoff; watches are
  aggregated to minutes_watched AFTER that filter (pipeline.data).
- Test = ratings at or after the cutoff. Test watches are not used.
- check_no_leakage() fails the run if any test pair is in train ratings or
  train watches, or any train event is at/after the cutoff.

Which held-out pairs count is an OPEN team decision (carry-over C2), so it is
selectable; split_meta.json records the rule used and the counts for both:
- m1 (default, the M1 behaviour): test drops pairs already RATED before the
  cutoff; pre-cutoff WATCH pairs that are rated in test are removed from
  train. Keeps M1 numbers comparable, but train depends on test labels.
- unseen: train is independent of test; test drops pairs the user already
  rated OR watched before the cutoff. Leakage-free, smaller test set.

Writes to <data>/processed/: train_data.pkl, test_data.pkl,
user_activity.pkl (segment reporting) and split_meta.json (cutoff, counts).
"""

import argparse
import json
import os
import pickle

import pandas as pd

from evaluation.eval_harness import relevant_items, segment_of, user_activity
from pipeline import config
from pipeline.data import (aggregate_watches, empty_watches, load_ratings, load_watches,
                           pair_index, to_triples)


class LeakageError(AssertionError):
    """Raised when a held-out pair is visible in training data."""


def temporal_cutoff(ratings, test_ratio=0.2):
    """Timestamp at the (1 - test_ratio) quantile of rating times."""
    if len(ratings) == 0:
        raise ValueError("No ratings to split")
    if not 0 < test_ratio < 1:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")
    times = ratings["timestamp"].sort_values(kind="stable").reset_index(drop=True)
    return times.iloc[min(int(len(times) * (1 - test_ratio)), len(times) - 1)]


TEST_RULES = ("m1", "unseen")
DEFAULT_TEST_RULE = "m1"


def make_split(ratings, watches=None, test_ratio=0.2, cutoff=None, rule=DEFAULT_TEST_RULE):
    """
    Pure split of in-memory frames (see the module docstring for the rules).

    Returns (train_data, test_data, info) where the data dicts are in the
    ModelInterface format and info has the cutoff and what was dropped.
    """
    if rule not in TEST_RULES:
        raise ValueError(f"unknown test rule {rule!r} (expected one of {TEST_RULES})")
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else temporal_cutoff(ratings, test_ratio)
    if watches is None:
        watches = empty_watches()

    train_r = ratings[ratings["timestamp"] < cutoff]
    test_r = ratings[ratings["timestamp"] >= cutoff]
    pre_watches = watches[watches["timestamp"] < cutoff]
    train_w = aggregate_watches(pre_watches)

    # Counts for BOTH rules are computed every time, so the team can compare
    # them from one split_meta.json. On the M1 snapshot nearly every test
    # rating was watched before the cutoff ("watched before, rated after").
    test_pairs = pair_index(test_r)
    already_rated = test_pairs.isin(pair_index(train_r))
    already_watched = test_pairs.isin(pair_index(train_w)) & ~already_rated
    already_seen = already_rated | already_watched
    m1_test_pairs = pair_index(test_r[~already_rated])
    m1_watch_overlap = pair_index(train_w).isin(m1_test_pairs)

    if rule == "m1":
        test_r = test_r[~already_rated]
        train_w = train_w[~m1_watch_overlap]
    else:
        test_r = test_r[~already_seen]

    train_data = {
        "ratings": to_triples(train_r, "rating"),
        "watches": to_triples(train_w, "minutes_watched"),
    }
    test_data = {
        "ratings": to_triples(test_r, "rating"),
        "watches": [],
    }
    check_no_leakage(train_data, test_data)
    if (len(train_r) and train_r["timestamp"].max() >= cutoff) or \
            (len(pre_watches) and pre_watches["timestamp"].max() >= cutoff):
        raise LeakageError("train contains events at or after the cutoff")

    info = {
        "cutoff_time": str(cutoff),
        "watch_events_before_cutoff": int(len(pre_watches)),
        "watch_events_excluded": int(len(watches) - len(pre_watches)),
        "test_rule": rule,
        "test_ratings_before_drop": int(len(test_pairs)),
        "test_ratings_dropped": int(already_rated.sum() if rule == "m1" else already_seen.sum()),
        "rules": {
            "m1": {
                "test_ratings_dropped_already_rated": int(already_rated.sum()),
                "test_ratings_kept": int((~already_rated).sum()),
                "train_watch_pairs_dropped_rated_in_test": int(m1_watch_overlap.sum()),
            },
            "unseen": {
                "test_ratings_dropped_already_rated": int(already_rated.sum()),
                "test_ratings_dropped_already_watched": int(already_watched.sum()),
                "test_ratings_kept": int((~already_seen).sum()),
                "train_watch_pairs_dropped_rated_in_test": 0,
            },
        },
    }
    return train_data, test_data, info


def check_no_leakage(train_data, test_data):
    """Fail if any held-out (user, movie) pair appears in train ratings or watches."""
    test_pairs = {(u, m) for key in ("ratings", "watches") for u, m, _ in test_data.get(key, [])}
    for key in ("ratings", "watches"):
        train_pairs = {(u, m) for u, m, _ in train_data.get(key, [])}
        overlap = test_pairs & train_pairs
        if overlap:
            raise LeakageError(
                f"{len(overlap)} test pairs also in train {key}, e.g. {next(iter(overlap))}")
    return True


def split_meta(train_data, test_data, info, activity):
    eval_users = set(relevant_items(test_data))
    segments = {"cold_start": 0, "light": 0, "heavy": 0}
    for uid in eval_users:
        segments[segment_of(activity.get(uid, 0))] += 1
    return {
        **info,
        "train_ratings": len(train_data["ratings"]),
        "train_watches": len(train_data["watches"]),
        "train_users": len(activity),
        "test_ratings": len(test_data["ratings"]),
        "evaluable_test_users": len(eval_users),
        "segments": segments,
        "rating_relevant_threshold": 6,
        "watch_relevant_minutes": 30,
    }


def save_split(train_data, test_data, meta, activity, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, obj in (("train_data.pkl", train_data), ("test_data.pkl", test_data),
                      ("user_activity.pkl", activity)):
        with open(os.path.join(out_dir, name), "wb") as f:
            pickle.dump(obj, f)
    with open(os.path.join(out_dir, "split_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def load_split(processed_dir=None):
    """(train_data, test_data, meta) as written by save_split."""
    d = processed_dir or config.processed_dir()
    with open(os.path.join(d, "train_data.pkl"), "rb") as f:
        train_data = pickle.load(f)
    with open(os.path.join(d, "test_data.pkl"), "rb") as f:
        test_data = pickle.load(f)
    meta_path = os.path.join(d, "split_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return train_data, test_data, meta


def filter_since(df, since):
    return df if since is None else df[df["timestamp"] >= pd.Timestamp(since)]


# Events stamped after ingest (plus clock skew) or before the service existed
# cannot be real. 7,000 ratings dated 2099 used to move the split cutoff to
# 2099, so the "test set" was the fake flood (red-team R05).
CLOCK_SKEW = pd.Timedelta(hours=1)
EVENT_FLOOR = pd.Timestamp("2020-01-01")


def ingest_time(raw_dir):
    """When the raw files were read from Kafka (ingest_stats.json), else now; naive UTC."""
    from pipeline.ingest import read_stats
    stamp = (read_stats(raw_dir) or {}).get("ingested_at")
    try:
        t = pd.Timestamp(stamp) if stamp else pd.Timestamp.now(tz="UTC")
    except ValueError:
        t = pd.Timestamp.now(tz="UTC")
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC").tz_localize(None)


def drop_implausible_times(frames, now, skew=CLOCK_SKEW, floor=EVENT_FLOOR):
    """
    Drop events after now + skew or before floor from each named frame.
    Returns (frames, info) with the counts for split_meta.json.
    """
    limit = now + skew
    out, info = {}, {"event_time_limit": str(limit), "event_time_floor": str(floor),
                     "dropped_future_events": {}, "dropped_before_floor": {}}
    for name, df in frames.items():
        future = df["timestamp"] > limit
        past = df["timestamp"] < floor
        info["dropped_future_events"][name] = int(future.sum())
        info["dropped_before_floor"][name] = int(past.sum())
        if future.any() or past.any():
            print(f"WARNING: {name}: dropped {int(future.sum()):,} events after {limit} "
                  f"and {int(past.sum()):,} before {floor}")
            df = df[~(future | past)]
        out[name] = df
    return out, info


def load_raw(raw_dir, since=None):
    """
    (ratings, watches, info): raw frames after filter_since, the time sanity check,
    the youth filter (pipeline.compliance: no events of users under 18 or of unknown
    age) and the catalog filter (pipeline.catalog_guard: no events for movies that
    are not in the catalog). Every training and evaluation path reads raw data here.
    """
    from pipeline.compliance import exclude_minors
    ratings = filter_since(load_ratings(os.path.join(raw_dir, "ratings.csv")), since)
    watches = filter_since(load_watches(os.path.join(raw_dir, "watches.csv")), since)
    frames, info = drop_implausible_times({"ratings": ratings, "watches": watches},
                                          ingest_time(raw_dir))
    frames, info["youth_filter"], _ = exclude_minors(frames, os.path.join(raw_dir, "users.jsonl"))
    # Security (pipeline/catalog_guard.py): injected events for movies that do not exist.
    from pipeline.catalog_guard import exclude_unknown_movies
    frames, info["catalog_filter"] = exclude_unknown_movies(frames, os.path.join(raw_dir, "movies.jsonl"))
    return frames["ratings"], frames["watches"], info


def load_all_data(since=None, raw_dir=None):
    """
    Every raw event as one training set (production builds, `--all-data`):
    all ratings plus all aggregated watches, no held-out window. A model
    trained on this has seen the test period and cannot be evaluated offline.
    """
    raw_dir = raw_dir or config.raw_dir()
    ratings, watches, time_info = load_raw(raw_dir, since)
    if len(ratings) == 0:
        raise ValueError("No ratings to train on")
    from pipeline.feedback import organic_popularity
    attributed, organic = organic_popularity(ratings, watches)
    train_data = {
        "ratings": to_triples(ratings, "rating"),
        "watches": to_triples(aggregate_watches(watches), "minutes_watched"),
        "rec_attributed": attributed,
    }
    time_info = {**time_info, "organic_popularity": organic}
    data_end = max(ratings["timestamp"].max(),
                   watches["timestamp"].max() if len(watches) else ratings["timestamp"].max())
    meta = {"all_data": True, "cutoff_time": None, "data_end": str(data_end),
            "test_rule": None, "since": str(since) if since else None, **time_info}
    return train_data, meta


def split(test_ratio=0.2, since=None, raw_dir=None, out_dir=None, rule=DEFAULT_TEST_RULE):
    """Raw CSVs -> processed split on disk. Returns split_meta."""
    raw_dir = raw_dir or config.raw_dir()
    out_dir = out_dir or config.processed_dir()

    ratings, watches, time_info = load_raw(raw_dir, since)
    print(f"Ratings: {len(ratings):,} | watch events: {len(watches):,}"
          + (f" (since {since})" if since else ""))

    train_data, test_data, info = make_split(ratings, watches, test_ratio=test_ratio, rule=rule)
    # Feedback loop (pipeline/feedback.py): pairs our recommendations caused do not count
    # toward popularity. Saved next to the split so tuning uses the same set.
    from pipeline.feedback import organic_popularity
    attributed, organic = organic_popularity(ratings, watches)
    train_data["rec_attributed"] = attributed
    activity = user_activity(train_data)
    meta = {**split_meta(train_data, test_data, info, activity), **time_info,
            "organic_popularity": organic}
    if since:
        meta["since"] = str(since)
    save_split(train_data, test_data, meta, activity, out_dir)
    with open(os.path.join(out_dir, "rec_attributed.pkl"), "wb") as f:
        pickle.dump(attributed, f)

    print(f"Cutoff: {meta['cutoff_time']}")
    print(f"Train: {meta['train_ratings']:,} ratings + {meta['train_watches']:,} watch pairs")
    m1, unseen = meta["rules"]["m1"], meta["rules"]["unseen"]
    print(f"Test rule: {meta['test_rule']}")
    print(f"Test:  {meta['test_ratings']:,} ratings "
          f"({meta['test_ratings_dropped']:,} of {meta['test_ratings_before_drop']:,} dropped)")
    print(f"  m1:     drops {m1['test_ratings_dropped_already_rated']:,} already-rated test pairs, "
          f"removes {m1['train_watch_pairs_dropped_rated_in_test']:,} train watch pairs "
          f"rated in test")
    print(f"  unseen: drops {unseen['test_ratings_dropped_already_rated']:,} already-rated + "
          f"{unseen['test_ratings_dropped_already_watched']:,} already-watched test pairs, "
          f"train unchanged")
    print("Leakage check passed: no test pair in train ratings or watches.")
    print(f"Segments: {meta['segments']}")
    print(f"Saved split to {out_dir}/")
    return meta


def add_arguments(parser):
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--since", default=None,
                        help="Only use events at/after this time (e.g. 2026-10-01)")
    parser.add_argument("--test-rule", choices=TEST_RULES, default=DEFAULT_TEST_RULE,
                        help="Which held-out pairs count (C2, open decision; default m1)")


def run(args):
    return split(test_ratio=args.test_ratio, since=args.since, rule=args.test_rule)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Time-based train/test split")
    add_arguments(parser)
    run(parser.parse_args(argv))
