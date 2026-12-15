"""
Evaluate step: offline metrics for a trained model version, computed with
evaluation/eval_harness.py on the processed test split.

    python -m pipeline evaluate --model b                 # newest version
    python -m pipeline evaluate --model b --version 20261021T120000Z

Writes <version dir>/evaluation.json: NDCG@20 / Hit@20 / Precision@20 overall
and per segment (cold-start / light / heavy), coverage, personalization,
inference latency, model size and training time from metadata.json.
"""

import argparse
import json
import os
from datetime import datetime, timezone

from evaluation.eval_harness import (
    evaluate_accuracy,
    evaluate_segments,
    measure_beyond_accuracy,
    measure_inference_cost,
    relevant_items,
    user_activity,
)
from pipeline import config
from pipeline.split import load_split
from pipeline.train import ARTIFACT, METADATA, build_model, latest_version

SAMPLE_USERS = 500


def load_artifact(version_dir):
    """(model, metadata) for a version directory written by pipeline.train."""
    with open(os.path.join(version_dir, METADATA)) as f:
        metadata = json.load(f)
    model = build_model(metadata["model"])
    model.load(os.path.join(version_dir, metadata.get("artifact", ARTIFACT)))
    return model, metadata


def catalog_size(model, train_data):
    ids = getattr(model, "movie_ids", None)
    if ids:
        return len(ids)
    return len({m for k in ("ratings", "watches") for _, m, _ in train_data.get(k, [])})


def evaluate_model(model, train_data, test_data, k=20, sample_users=SAMPLE_USERS):
    """All offline metrics for a trained model, as a JSON-ready dict."""
    relevant = relevant_items(test_data)
    activity = user_activity(train_data)
    sample = list(relevant)[:sample_users]

    accuracy = evaluate_accuracy(model, test_data, k=k)
    segments = evaluate_segments(model, relevant, activity, k=k)
    beyond = measure_beyond_accuracy(model, sample, catalog_size(model, train_data), k=k)
    inference = measure_inference_cost(model, sample, k=k) if sample else {}
    return {
        "accuracy": {key: float(v) for key, v in accuracy.items()},
        "segments": segments,
        "beyond_accuracy": beyond,
        "inference": {key: float(v) for key, v in inference.items()},
    }


def evaluate(key, version=None, models_root=None, processed_dir=None, output=None):
    """Evaluate one saved version and write evaluation.json next to it."""
    if version:
        version_dir = os.path.join(models_root or config.models_dir(), key, version)
    else:
        version_dir = latest_version(key, models_root)
    if not version_dir or not os.path.exists(os.path.join(version_dir, METADATA)):
        raise FileNotFoundError(f"No trained version of model {key!r}; run `python -m pipeline train`")

    model, metadata = load_artifact(version_dir)
    if metadata.get("all_data"):
        raise ValueError(f"{version_dir} was trained on all data (incl. the test window); "
                         f"evaluate the held-out version instead")
    train_data, test_data, split_meta = load_split(processed_dir)
    if metadata.get("training_cutoff") and split_meta.get("cutoff_time") \
            and metadata["training_cutoff"] != split_meta["cutoff_time"]:
        # A model trained on another split may have seen these test pairs.
        raise ValueError(f"model cutoff {metadata['training_cutoff']} != "
                         f"split cutoff {split_meta['cutoff_time']}; re-run split or train")

    if metadata.get("test_rule") and split_meta.get("test_rule") \
            and metadata["test_rule"] != split_meta["test_rule"]:
        # Under m1 the training watches depend on the test set, so a model
        # trained under one rule is not a fair (or leak-free) fit for the other.
        raise ValueError(f"model test rule {metadata['test_rule']} != split test rule "
                         f"{split_meta['test_rule']}; re-run split or train")

    print(f"Evaluating {metadata['model_name']} {metadata['version']}...")
    result = evaluate_model(model, train_data, test_data)
    result.update({
        "model": key,
        "version": metadata["version"],
        "model_name": metadata["model_name"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_cutoff": metadata.get("training_cutoff"),
        "test_rule": split_meta.get("test_rule"),
        "training_seconds": metadata.get("training_seconds"),
        "size_mb": metadata.get("artifact_bytes", 0) / (1024 * 1024),
        "split": split_meta,
    })

    acc = result["accuracy"]
    print(f"  NDCG@20 {acc['ndcg@20']:.4f} | Hit@20 {acc['hit_rate@20']:.4f} | "
          f"users {int(acc['num_users_evaluated']):,}")
    for seg, vals in result["segments"].items():
        print(f"    {seg:<11} NDCG {vals['ndcg@20']:.4f} | n={vals['num_users']:,}")
    print(f"  coverage@20 {result['beyond_accuracy']['coverage@20']:.4f} | "
          f"personalization {result['beyond_accuracy']['personalization']:.4f}")

    output = output or os.path.join(version_dir, "evaluation.json")
    with open(output, "w") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"Saved {output}")
    return result


def add_arguments(parser):
    parser.add_argument("--model", default="b")
    parser.add_argument("--version", default=None, help="Default: newest version")
    parser.add_argument("--output", default=None, help="Default: <version dir>/evaluation.json")


def run(args):
    return evaluate(args.model, version=args.version, output=args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline evaluation of a trained model version")
    add_arguments(parser)
    run(parser.parse_args(argv))
