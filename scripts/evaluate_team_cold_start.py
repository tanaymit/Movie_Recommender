"""Evaluate a fitted cold-start model on the team's processed test split."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import time

import numpy as np

from evaluation.eval_harness import ndcg_at_k
from models.cold_start import ColdStartRecommender, read_profiles
from pipeline import config
from scripts.evaluate_cold_start import confidence


def evaluate(args):
    with args.train.open("rb") as f:
        train = pickle.load(f)
    seen = {str(uid) for key in ("ratings", "watches") for uid, _, _ in train.get(key, [])}
    with args.test.open("rb") as f:
        test = pickle.load(f)
    relevant = defaultdict(set)
    for key, cutoff in [("ratings", 6), ("watches", 30)]:
        for uid, mid, value in test.get(key, []):
            if str(uid) not in seen and value >= cutoff:
                relevant[str(uid)].add(str(mid))
    if not relevant:
        raise ValueError("No cold users with positive held-out interactions")
    model = ColdStartRecommender.load(args.model)
    profiles = read_profiles(args.users)
    popular = model.recommend()
    baseline, scores, latency, changed = [], [], [], 0
    for uid, truth in relevant.items():
        start = time.perf_counter()
        recs = model.recommend(profiles.get(uid))
        latency.append((time.perf_counter()-start)*1000)
        baseline.append(ndcg_at_k(popular, truth))
        scores.append(ndcg_at_k(recs, truth))
        changed += recs != popular
    delta = np.array(scores)-baseline
    result = dict(users=len(relevant), baseline_ndcg20=float(np.mean(baseline)),
                  cold_start_ndcg20=float(np.mean(scores)), mean_delta=float(delta.mean()),
                  delta_95pct_bootstrap=confidence(delta), changed_list_fraction=changed/len(relevant),
                  latency_p95_ms=float(np.percentile(latency,95)),
                  profile_cache_hits=sum(uid in profiles for uid in relevant),
                  caveat="I evaluate cold users with cached profiles on the processed split.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path(config.processed_dir(), "train_data.pkl"))
    parser.add_argument("--test", type=Path, default=Path(config.processed_dir(), "test_data.pkl"))
    parser.add_argument("--users", type=Path, default=Path(config.raw_path("users.jsonl")))
    parser.add_argument("--model", type=Path, default=Path(config.models_dir(), "cold_start.pkl"))
    parser.add_argument("--output", type=Path, default=Path(config.data_dir(), "cold_start_team_evaluation.json"))
    evaluate(parser.parse_args())
