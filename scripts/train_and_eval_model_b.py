#!/usr/bin/env python3
"""
Train Model B on processed train_data and evaluate with evaluation/eval_harness.py.

Mirrors scripts/train_and_eval_model_a.py so the two models are measured with
the same harness, on the same split, on the same machine.

Adds a per-segment accuracy breakdown (cold-start / light / heavy users), since
the value of a content-based model is concentrated in the users collaborative
filtering cannot represent.

Usage:
    PYTHONPATH=. python3 scripts/train_and_eval_model_b.py
"""

import json
import os
import pickle
from collections import defaultdict

import numpy as np

from models.model_b.content_based import ContentBasedRecommender
from pipeline import config
from evaluation.eval_harness import (
    evaluate_accuracy,
    measure_training_cost,
    measure_inference_cost,
    measure_model_size,
    ndcg_at_k,
    hit_rate_at_k,
    print_comparison_table,
)

DATA_PROCESSED = config.processed_dir()
MODEL_DIR = config.models_dir()
RESULTS_DIR = config.output_results_dir()


def segment_users(train_data, test_users):
    """
    Split test users into cold-start / light / heavy by training-set activity.

    - cold-start: no interactions at all in the training window
    - light:      1-4 training interactions
    - heavy:      5+ training interactions
    """
    # Prefer the activity counts written by split_data.py (distinct items per
    # user before the cutoff); fall back to recomputing from train_data.
    activity_path = os.path.join(DATA_PROCESSED, "user_activity.pkl")
    if os.path.exists(activity_path):
        with open(activity_path, "rb") as f:
            counts = pickle.load(f)
    else:
        counts = defaultdict(int)
        seen_pairs = defaultdict(set)
        for uid, mid, _ in train_data.get("ratings", []):
            seen_pairs[uid].add(mid)
        for uid, mid, _ in train_data.get("watches", []):
            seen_pairs[uid].add(mid)
        counts = {u: len(v) for u, v in seen_pairs.items()}

    segments = {"cold_start": [], "light": [], "heavy": []}
    for uid in test_users:
        c = counts.get(uid, 0)
        if c == 0:
            segments["cold_start"].append(uid)
        elif c < 5:
            segments["light"].append(uid)
        else:
            segments["heavy"].append(uid)
    return segments


def evaluate_segments(model, train_data, test_data, k=20):
    """Report NDCG@k and Hit Rate@k separately for each user segment."""
    user_relevant = defaultdict(set)
    for uid, mid, rating in test_data.get("ratings", []):
        if rating >= 6:
            user_relevant[uid].add(mid)
    for uid, mid, minutes in test_data.get("watches", []):
        if minutes >= 30:
            user_relevant[uid].add(mid)

    segments = segment_users(train_data, list(user_relevant.keys()))

    results = {}
    for seg_name, uids in segments.items():
        ndcgs, hits = [], []
        for uid in uids:
            relevant = user_relevant[uid]
            if not relevant:
                continue
            try:
                recs = model.recommend(uid, n=k)
            except Exception:
                recs = []
            ndcgs.append(ndcg_at_k(recs, relevant, k))
            hits.append(hit_rate_at_k(recs, relevant, k))

        results[seg_name] = {
            f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
            f"hit_rate@{k}": float(np.mean(hits)) if hits else 0.0,
            "num_users": len(ndcgs),
        }
    return results


def measure_coverage_personalization(model, user_ids, catalog_size, k=20, pairs=500, seed=42):
    """
    Beyond-accuracy measures.

    Coverage@k:      distinct movies recommended across users / catalog size
    Personalization: 1 - mean Jaccard overlap between sampled pairs of top-k lists
    """
    rng = np.random.default_rng(seed)
    rec_lists = {}
    distinct = set()

    for uid in user_ids:
        try:
            recs = model.recommend(uid, n=k)
        except Exception:
            recs = []
        rec_lists[uid] = set(recs)
        distinct.update(recs)

    uids = [u for u in user_ids if rec_lists[u]]
    overlaps = []
    if len(uids) >= 2:
        for _ in range(pairs):
            a, b = rng.choice(len(uids), size=2, replace=False)
            sa, sb = rec_lists[uids[a]], rec_lists[uids[b]]
            union = len(sa | sb)
            overlaps.append(len(sa & sb) / union if union else 0.0)

    return {
        "coverage@20": len(distinct) / catalog_size if catalog_size else 0.0,
        "distinct_items_recommended": len(distinct),
        "catalog_size": catalog_size,
        "personalization": 1.0 - float(np.mean(overlaps)) if overlaps else 0.0,
    }


def main():
    print(f"Loading data from {DATA_PROCESSED}...")
    with open(os.path.join(DATA_PROCESSED, "train_data.pkl"), "rb") as f:
        train_data = pickle.load(f)
    with open(os.path.join(DATA_PROCESSED, "test_data.pkl"), "rb") as f:
        test_data = pickle.load(f)

    print(f"Train ratings: {len(train_data['ratings']):,}, watches: {len(train_data['watches']):,}")
    print(f"Test ratings: {len(test_data['ratings']):,}")

    model = ContentBasedRecommender()

    print("\n--- Measuring Training Cost ---")
    training_res = measure_training_cost(model, train_data, num_runs=3)
    print(f"Median training time: {training_res['training_time_median_s']:.2f}s")

    print("\n--- Measuring Prediction Accuracy (Offline) ---")
    acc_res = evaluate_accuracy(model, test_data, k=20)
    print(f"NDCG@20: {acc_res['ndcg@20']:.4f}")
    print(f"Hit Rate@20: {acc_res['hit_rate@20']:.4f}")
    print(f"Precision@20: {acc_res['precision@20']:.4f}")
    print(f"Users evaluated: {acc_res['num_users_evaluated']:,}")

    print("\n--- Accuracy by User Segment ---")
    seg_res = evaluate_segments(model, train_data, test_data, k=20)
    for seg, vals in seg_res.items():
        print(f"  {seg:<12} NDCG@20: {vals['ndcg@20']:.4f} | "
              f"Hit Rate@20: {vals['hit_rate@20']:.4f} | users: {vals['num_users']:,}")

    print("\n--- Measuring Inference Cost ---")
    test_user_sample = list({r[0] for r in test_data['ratings']})[:500]
    inf_res = measure_inference_cost(model, test_user_sample, k=20)
    print(f"Latency p50: {inf_res['latency_p50_ms']:.2f}ms")
    print(f"Latency p95: {inf_res['latency_p95_ms']:.2f}ms")
    print(f"Throughput: {inf_res['throughput_req_per_s']:.1f} req/s")

    print("\n--- Measuring Beyond-Accuracy Qualities ---")
    beyond_res = measure_coverage_personalization(
        model, test_user_sample, catalog_size=len(model.movie_ids), k=20
    )
    print(f"Coverage@20: {beyond_res['coverage@20']:.4f} "
          f"({beyond_res['distinct_items_recommended']:,} of {beyond_res['catalog_size']:,} items)")
    print(f"Personalization: {beyond_res['personalization']:.4f}")

    print("\n--- Measuring Model Size ---")
    os.makedirs(MODEL_DIR, exist_ok=True)
    saved_model_path = os.path.join(MODEL_DIR, "model_b_content.pkl")
    size_res = measure_model_size(model, saved_model_path)
    print(f"Model size: {size_res['model_size_mb']:.2f} MB ({saved_model_path})")

    results = {
        model.name(): {
            'accuracy': acc_res,
            'training': training_res,
            'inference': inf_res,
            'size': size_res,
        }
    }
    print_comparison_table(results)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "model_b_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "model": model.name(),
            "accuracy": acc_res,
            "segments": seg_res,
            "beyond_accuracy": beyond_res,
            "training": {k: float(v) for k, v in training_res.items()},
            "inference": {k: float(v) for k, v in inf_res.items()},
            "size": {"model_size_mb": size_res['model_size_mb']},
        }, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
