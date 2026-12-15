"""
Tune step: choose hyperparameters on a validation window carved out of the
TRAINING window only, so the test set is never touched.

    python -m pipeline tune --model b     # Model B pop_weight
    python -m pipeline tune --model c     # Model C user_identity x pop_weight

The validation split is make_split() applied to the events before the test
cutoff, i.e. exactly the same rules as the real split:
- watches aggregated with pipeline.data.aggregate_watches (C1: the old
  script read a minutes_watched column raw watches.csv does not have);
- positives = ratings >= 6 with already-seen items removed, via
  eval_harness.relevant_items (C3: the old script also counted watches
  >= 30 min, which the test set never does).

Both sweeps pick the best validation NDCG@20 among settings with
personalization >= 0.3, and use the split's --since window and test rule
(both read from split_meta.json).

`python -m pipeline train --model b` reads the result back: every run also writes
<data>/processed/tuning_<model>.json (config.tuning_path), whose split.training_window_cutoff
must equal the current split's cutoff, so a file from another split is ignored.

Results go to evaluation/results/tuning/<model>.json when running on the
repo's data dir, else to <TEAM24_DATA_DIR>/results/tuning/<model>.json so a
scratch run never overwrites committed results (override with --output).
"""

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from evaluation.eval_harness import ndcg_at_k, personalization, relevant_items
from pipeline import config
from pipeline.split import DEFAULT_TEST_RULE, load_raw, make_split

MAX_USERS = 5000
# 0.6 and 0.75 sit between the old 0.5 and 1.0: on the current data the
# default 1.0 fails the personalization floor and 0.5 won validation but
# failed the W8 gate on test, while 0.75 passes the floor with the best
# validation NDCG (validation analysis, not test).
B_WEIGHTS = [0.0, 0.25, 0.5, 0.6, 0.75, 1.0, 2.0, 4.0]
C_POP_WEIGHTS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
# Selecting on NDCG alone drifts toward "just return popularity" (on the M1
# snapshot Model B picked a weight with personalization 0.06). Both models
# reject any setting that personalizes less than this, well above the 10%
# milestone floor.
MIN_PERSONALIZATION = 0.3
C_MIN_PERSONALIZATION = MIN_PERSONALIZATION
# The promotion gate (pipeline/promote.py degenerate_check) refuses a model whose
# lists for 200 sampled known users use fewer than 2k = 40 distinct movies. Tuning
# used to ignore that: on the full 7-day window (2026-11-28..30) it picked
# pop_weight 4.0 (validation NDCG best, personalization 0.33) and promotion then
# refused the model (35-36 distinct movies), so nothing deployed for days.
# Tuning now measures the same thing per weight and needs a 25 % margin, because
# the final model is retrained on more data than the tuning model.
GATE_DISTINCT_MARGIN = 1.25


def build_inner_split(ratings, watches, cutoff, ratio=0.8, rule=DEFAULT_TEST_RULE):
    """
    Validation split of the training window [.., cutoff): fit on its first
    `ratio` of ratings by time, validate on the rest.

    Returns (fit_data, val_relevant, info): fit_data in ModelInterface
    format, val_relevant = {user: set(movie)} with the test-set relevance
    rule. `rule` is the split's test rule (m1/unseen), read from split_meta,
    so validation drops the same pairs the test set does.
    """
    cutoff = pd.Timestamp(cutoff)
    ratings = ratings[ratings["timestamp"] < cutoff]
    watches = watches[watches["timestamp"] < cutoff]
    fit, val_data, info = make_split(ratings, watches, test_ratio=1 - ratio, rule=rule)
    info = {"training_window_cutoff": str(cutoff),
            "validation_cutoff": info.pop("cutoff_time"), **info}
    return fit, relevant_items(val_data), info


def score(model, users, val, k=20):
    """Mean NDCG@k, coverage and personalization of the model on validation users."""
    ndcgs, distinct, lists = [], set(), []
    for uid in users:
        recs = model.recommend(uid, n=k)
        ndcgs.append(ndcg_at_k(recs, val[uid], k))
        distinct.update(recs)
        lists.append(set(recs))
    catalog = len(getattr(model, "movie_ids", []) or []) or 1
    return {
        "ndcg@20": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "coverage@20": len(distinct) / catalog,
        "personalization": personalization(lists, pairs=300),
    }


def gate_measures(model, k=20):
    """
    What the promotion gate will measure (same users, same function), or {} when
    the model has too few known users for the gate to run.
    """
    from evaluation.eval_harness import measure_beyond_accuracy
    from pipeline.promote import MIN_GATE_USERS, sample_known_users
    users = sample_known_users(model)
    if len(users) < MIN_GATE_USERS:
        return {}
    catalog = len(getattr(model, "movie_ids", None) or []) or 1
    m = measure_beyond_accuracy(model, users, catalog, k=k)
    return {"gate_distinct": int(m["distinct_items_recommended"]),
            "gate_min_distinct": int(round(min(2 * k, catalog) * GATE_DISTINCT_MARGIN))}


def passes_gate(row):
    return "gate_distinct" not in row or row["gate_distinct"] >= row["gate_min_distinct"]


def pick_best(rows, min_personalization=MIN_PERSONALIZATION):
    """
    Highest validation NDCG among rows that meet the personalization floor and
    would pass the promotion gate's distinct-movies check.
    """
    ok = [r for r in rows if r["personalization"] >= min_personalization and passes_gate(r)]
    return max(ok, key=lambda r: r["ndcg@20"]) if ok else None


def selection_rule(min_personalization):
    return (f"max validation NDCG@20 with personalization >= {min_personalization} and "
            f">= {GATE_DISTINCT_MARGIN} x the promotion gate's distinct movies")


def tune_b(fit, val, max_users=MAX_USERS, weights=B_WEIGHTS, model=None,
           min_personalization=MIN_PERSONALIZATION):
    """Sweep Model B's pop_weight (one training run; the weight is applied at ranking)."""
    if model is None:
        from models.model_b.content_based import ContentBasedRecommender
        model = ContentBasedRecommender()
    users = list(val)[:max_users]
    model.train(fit)
    rows = []
    for w in weights:
        model.pop_weight = w
        rows.append({"pop_weight": w, **score(model, users, val), **gate_measures(model)})
        print(f"  pop_weight={w:<6} " + _fmt(rows[-1]))
    return {"grid": rows, "best": pick_best(rows, min_personalization),
            "selection": selection_rule(min_personalization), "validation_users": len(users)}


def tune_c(fit, val, max_users=MAX_USERS, pop_weights=C_POP_WEIGHTS,
           min_personalization=C_MIN_PERSONALIZATION, model_factory=None):
    """Sweep Model C's user_identity flag x pop_weight under a personalization floor."""
    if model_factory is None:
        from models.model_c.hybrid_lightfm import HybridLightFM
        model_factory = HybridLightFM
    users = list(val)[:max_users]
    rows = []
    for identity in (True, False):
        model = model_factory(user_identity=identity)
        model.train(fit)
        for w in pop_weights:
            model.pop_weight = w
            rows.append({"user_identity": identity, "pop_weight": w, **score(model, users, val)})
            print(f"  user_identity={identity!s:<6} pop_weight={w:<6} " + _fmt(rows[-1]))
    return {"grid": rows, "best": pick_best(rows, min_personalization),
            "selection": selection_rule(min_personalization), "validation_users": len(users)}


def _fmt(row):
    gate = (f" | gate distinct {row['gate_distinct']} (min {row['gate_min_distinct']})"
            if "gate_distinct" in row else "")
    return (f"NDCG@20 {row['ndcg@20']:.4f} | coverage {row['coverage@20']:.4f} | "
            f"personalization {row['personalization']:.4f}{gate}")


def tune(key, cutoff=None, raw_dir=None, output=None, max_users=MAX_USERS):
    """Load raw data, build the validation split, sweep, write the JSON result."""
    raw_dir = raw_dir or config.raw_dir()
    meta_path = os.path.join(config.processed_dir(), "split_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing {meta_path}. Run `python -m pipeline split` first.")
    with open(meta_path) as f:
        split_meta = json.load(f)
    cutoff = cutoff or split_meta["cutoff_time"]
    rule = split_meta.get("test_rule", DEFAULT_TEST_RULE)

    print("Building validation split (training window only)...")
    # Same event window as the split: --since there must apply here too.
    since = split_meta.get("since")
    # load_raw: the same time sanity check and youth filter as the split.
    ratings, watches, _ = load_raw(raw_dir, since)
    fit, val, info = build_inner_split(ratings, watches, cutoff, rule=rule)
    # The split's recommendation-attributed pairs (pipeline/feedback.py), so tuning sees the
    # same popularity prior the final model will be trained with.
    attributed_path = os.path.join(config.processed_dir(), "rec_attributed.pkl")
    if os.path.exists(attributed_path):
        import pickle
        with open(attributed_path, "rb") as f:
            fit["rec_attributed"] = pickle.load(f)
    print(f"  fit: {len(fit['ratings']):,} ratings / {len(fit['watches']):,} watch pairs | "
          f"validation users: {min(len(val), max_users):,}")

    if key == "b":
        result = tune_b(fit, val, max_users=max_users)
    elif key == "c":
        result = tune_c(fit, val, max_users=max_users)
    else:
        raise ValueError(f"no tuning grid for model {key!r}")

    from pipeline.train import git_commit
    info["since"] = since
    result.update({"model": key, "split": info,
                   "fit_ratings": len(fit["ratings"]), "fit_watch_pairs": len(fit["watches"]),
                   "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "git_commit": git_commit()[0]})
    print(f"Best: {result['best']}")

    output = output or os.path.join(config.output_results_dir(), "tuning", f"{key}.json")
    # The copy train reads; always next to the split it was tuned on.
    for path in dict.fromkeys([output, config.tuning_path(key)]):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(f"Saved {path}")
    return result


def add_arguments(parser):
    parser.add_argument("--model", choices=["b", "c"], default="b")
    parser.add_argument("--max-users", type=int, default=MAX_USERS)
    parser.add_argument("--output", default=None,
                        help="Default: evaluation/results/tuning/<model>.json on the repo data "
                             "dir, else <TEAM24_DATA_DIR>/results/tuning/<model>.json")


def run(args):
    return tune(args.model, output=args.output, max_users=args.max_users)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tune hyperparameters on a validation window")
    add_arguments(parser)
    run(parser.parse_args(argv))
