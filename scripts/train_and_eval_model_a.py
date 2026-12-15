#!/usr/bin/env python3
"""
Train Model A on processed train_data and evaluate with evaluation/eval_harness.py.
"""

import os
import pickle
from models.model_a.collaborative_filtering import CollaborativeFilteringALS
from pipeline import config
from evaluation.eval_harness import (
    evaluate_accuracy,
    measure_training_cost,
    measure_inference_cost,
    measure_model_size,
    print_comparison_table
)

DATA_PROCESSED = config.processed_dir()
MODEL_DIR = config.models_dir()


def main():
    train_path = os.path.join(DATA_PROCESSED, "train_data.pkl")
    test_path = os.path.join(DATA_PROCESSED, "test_data.pkl")

    print(f"Loading data from {DATA_PROCESSED}...")
    with open(train_path, "rb") as f:
        train_data = pickle.load(f)
    with open(test_path, "rb") as f:
        test_data = pickle.load(f)

    print(f"Train ratings: {len(train_data['ratings']):,}, watches: {len(train_data['watches']):,}")
    print(f"Test ratings: {len(test_data['ratings']):,}")

    model = CollaborativeFilteringALS(factors=64, iterations=15, regularization=0.05)

    print("\n--- Measuring Training Cost ---")
    training_res = measure_training_cost(model, train_data, num_runs=3)
    print(f"Median training time: {training_res['training_time_median_s']:.2f}s")

    print("\n--- Measuring Prediction Accuracy (Offline) ---")
    acc_res = evaluate_accuracy(model, test_data, k=20)
    print(f"NDCG@20: {acc_res['ndcg@20']:.4f}")
    print(f"Hit Rate@20: {acc_res['hit_rate@20']:.4f}")
    print(f"Precision@20: {acc_res['precision@20']:.4f}")

    print("\n--- Measuring Inference Cost ---")
    test_user_sample = list({r[0] for r in test_data['ratings']})[:500]
    inf_res = measure_inference_cost(model, test_user_sample, k=20)
    print(f"Latency p50: {inf_res['latency_p50_ms']:.2f}ms")
    print(f"Latency p95: {inf_res['latency_p95_ms']:.2f}ms")
    print(f"Throughput: {inf_res['throughput_req_per_s']:.1f} req/s")

    print("\n--- Measuring Model Size ---")
    os.makedirs(MODEL_DIR, exist_ok=True)
    saved_model_path = os.path.join(MODEL_DIR, "model_a_als.pkl")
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


if __name__ == "__main__":
    main()
