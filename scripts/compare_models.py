#!/usr/bin/env python3
"""
Benchmark every candidate model on one split, on one machine, with one harness.

Produces the model comparison table required by Milestone 1: prediction
accuracy, training cost, inference cost, and model size for each candidate,
plus a popularity baseline and per-segment (cold-start / light / heavy)
accuracy so the cold-start story can be argued with numbers.

Usage:
    PYTHONPATH=. python3 scripts/compare_models.py
    PYTHONPATH=. python3 scripts/compare_models.py --models b popularity
    PYTHONPATH=. python3 scripts/compare_models.py --models c
"""

import argparse
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.eval_harness import (  # noqa: E402
    evaluate_accuracy,
    evaluate_segments,
    measure_beyond_accuracy,
    measure_inference_cost,
    measure_model_size,
    measure_training_cost,
    relevant_items,
    user_activity,
)
from models.popularity import PopularityBaseline  # noqa: E402,F401  (re-exported)
from pipeline import config  # noqa: E402
from pipeline.evaluate import catalog_size as catalog_size_for  # noqa: E402
from pipeline.train import build_model as get_model  # noqa: E402

SAMPLE_USERS = 500


def load_activity(train_data):
    """Distinct training items per user, used for segment reporting."""
    path = os.path.join(config.processed_dir(), "user_activity.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return user_activity(train_data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["popularity", "a", "b", "c"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", default=None,
                        help="Default: evaluation/results/comparison.json on the repo data "
                             "dir, else <TEAM24_DATA_DIR>/results/comparison.json")
    args = parser.parse_args()

    processed = config.processed_dir()
    with open(os.path.join(processed, "train_data.pkl"), "rb") as f:
        train_data = pickle.load(f)
    with open(os.path.join(processed, "test_data.pkl"), "rb") as f:
        test_data = pickle.load(f)

    relevant = relevant_items(test_data)
    activity = load_activity(train_data)
    sample_users = list(relevant.keys())[:SAMPLE_USERS]

    print(f"Train: {len(train_data['ratings']):,} ratings / {len(train_data['watches']):,} watches")
    print(f"Test:  {len(test_data['ratings']):,} ratings / {len(test_data['watches']):,} watches")
    print(f"Evaluable test users: {len(relevant):,}")

    all_results = {}
    for key in args.models:
        model = get_model(key)
        name = model.name()
        print(f"\n{'='*70}\n{name}\n{'='*70}")

        training = measure_training_cost(model, train_data, num_runs=args.runs)
        print(f"  training median: {training['training_time_median_s']:.2f}s")

        accuracy = evaluate_accuracy(model, test_data, k=20)
        print(f"  NDCG@20: {accuracy['ndcg@20']:.4f} | Hit@20: {accuracy['hit_rate@20']:.4f} "
              f"| users: {accuracy['num_users_evaluated']:,}")

        segments = evaluate_segments(model, relevant, activity, k=20)
        for seg, vals in segments.items():
            print(f"    {seg:<11} NDCG {vals['ndcg@20']:.4f} | Hit {vals['hit_rate@20']:.4f} "
                  f"| n={vals['num_users']:,}")

        inference = measure_inference_cost(model, sample_users, k=20)
        print(f"  latency p50 {inference['latency_p50_ms']:.2f}ms / "
              f"p95 {inference['latency_p95_ms']:.2f}ms | "
              f"{inference['throughput_req_per_s']:.0f} req/s")

        beyond = measure_beyond_accuracy(
            model, sample_users, catalog_size_for(model, train_data), k=20
        )
        print(f"  coverage@20 {beyond['coverage@20']:.4f} | "
              f"personalization {beyond['personalization']:.4f}")

        path = os.path.join(config.models_dir(), f"model_{key}.pkl")
        size = measure_model_size(model, path)
        print(f"  size {size['model_size_mb']:.2f} MB")

        all_results[name] = {
            "key": key,
            "accuracy": {k2: float(v) for k2, v in accuracy.items()},
            "segments": segments,
            "beyond_accuracy": beyond,
            "training": {k2: float(v) for k2, v in training.items()},
            "inference": {k2: float(v) for k2, v in inference.items()},
            "size_mb": size["model_size_mb"],
        }

    # Final table
    names = list(all_results)
    print(f"\n{'='*100}\nMODEL COMPARISON\n{'='*100}")
    header = f"{'Metric':<28}" + "".join(f"{n[:26]:<26}" for n in names)
    print(header)
    print("-" * len(header))
    rows = [
        ("NDCG@20", lambda r: f"{r['accuracy']['ndcg@20']:.4f}"),
        ("Hit Rate@20", lambda r: f"{r['accuracy']['hit_rate@20']:.4f}"),
        ("NDCG@20 cold-start", lambda r: f"{r['segments']['cold_start']['ndcg@20']:.4f} (n={r['segments']['cold_start']['num_users']})"),
        ("NDCG@20 light", lambda r: f"{r['segments']['light']['ndcg@20']:.4f} (n={r['segments']['light']['num_users']})"),
        ("NDCG@20 heavy", lambda r: f"{r['segments']['heavy']['ndcg@20']:.4f} (n={r['segments']['heavy']['num_users']})"),
        ("Coverage@20", lambda r: f"{r['beyond_accuracy']['coverage@20']:.4f}"),
        ("Personalization", lambda r: f"{r['beyond_accuracy']['personalization']:.4f}"),
        ("Training time (s)", lambda r: f"{r['training']['training_time_median_s']:.2f}"),
        ("Latency p50 (ms)", lambda r: f"{r['inference']['latency_p50_ms']:.2f}"),
        ("Latency p95 (ms)", lambda r: f"{r['inference']['latency_p95_ms']:.2f}"),
        ("Throughput (req/s)", lambda r: f"{r['inference']['throughput_req_per_s']:.0f}"),
        ("Model size (MB)", lambda r: f"{r['size_mb']:.2f}"),
    ]
    for label, fn in rows:
        print(f"{label:<28}" + "".join(f"{fn(all_results[n]):<26}" for n in names))
    print("=" * len(header))

    out = args.output or os.path.join(config.output_results_dir(), "comparison.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    meta_path = os.path.join(processed, "split_meta.json")
    payload = {"results": all_results}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            payload["split"] = json.load(f)
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
