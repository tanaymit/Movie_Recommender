"""
Single entry point for the learning pipeline.

    python -m pipeline ingest     [--num-messages N | --test]
    python -m pipeline merge-raw  --new DIR [--window-days 7] [--max-watch-events N]
    python -m pipeline fetch      movies|users (--from-data | --ids A,B | --max-id N)
    python -m pipeline profiles-db [--users PATH] [--out PATH]
    python -m pipeline profiles-refresh [--dir DIR] [--container NAME] [--bootstrap-from PATH]
    python -m pipeline split      [--test-ratio 0.2] [--since DATE] [--test-rule m1|unseen]
    python -m pipeline tune       --model b|c [--output PATH]
    python -m pipeline train      --model a|b|c|popularity [--version V] [--all-data] [--pop-weight X]
    python -m pipeline evaluate   --model b [--version V]
    python -m pipeline cold-start [--version V] [--all-data]
    python -m pipeline promote    --model b [--version V] [--cold-start-version V]
    python -m pipeline cost       [--num-messages N] [--from-snapshot PATH ...]
    python -m pipeline run        --model b [--all-data] [--pop-weight X]
        # split -> train -> evaluate -> cold-start -> promote (servable bundle)

All paths and endpoints come from pipeline/config.py (TEAM24_DATA_DIR,
TEAM24_API_URL, KAFKA_BOOTSTRAP, KAFKA_TOPIC).
"""

import argparse
import importlib
import sys

STEPS = {
    "e2-analysis": "Version-stratified E2 outcomes from logged exposures",
    "fairness": "Online Hit@20 by protected group + exposure concentration (M4 fairness audit)",
    "cost-tune": "Select cost penalty on validation data",
    "provenance": "Trace a request to its model and training inputs",
    "telemetry": "Frozen Kafka snapshot for online evaluation",
    "quality": "Schema and drift report for a data snapshot",
    "online": "Online Hit@20 from a production log snapshot",
    "experiment": "Per-variant online outcomes with statistical tests (A/B analysis)",
    "ingest": "Kafka -> raw ratings.csv / watches.csv",
    "merge-raw": "Fold a staged ingest into the rolling raw window (cap + days)",
    "fetch": "User/Movie API -> raw users.jsonl / movies.jsonl",
    "profiles-db": "users.jsonl -> read-only SQLite of cold-start profiles",
    "profiles-refresh": "Off-peak: fetch new served users, rebuild and swap the profile SQLite",
    "split": "Raw CSVs -> time-based train/test split",
    "tune": "Hyperparameter sweep on a validation window of train",
    "train": "Train one model -> versioned artifact",
    "evaluate": "Offline metrics for a trained version",
    "cold-start": "Train the shared cold-start model -> versioned artifact",
    "promote": "Bundle a model + cold start for serving, repoint serving/current",
    "cost": "Online cost: movie licensing from the stream, plus LLM spend",
    "youth-audit": "Check a model holds no data of users under 18 (M4 incident)",
    "safety-list": "movies.jsonl -> restricted (R/NC-17) movie list for the serving age filter",
}
MODULES = {"e2-analysis": "e2_analysis", "cost-tune": "cost_tune", "cold-start": "cold_start", "merge-raw": "merge", "profiles-db": "profiles_db",
           "profiles-refresh": "profiles_refresh", "youth-audit": "youth_audit",
           "safety-list": "safety_list"}


def run_all(args):
    """
    split -> train -> evaluate on the held-out split, then (for servable
    models) cold-start -> promote, so the run ends with a bundle in
    <data>/models/serving/<version>. With --all-data the promoted model and
    cold start are retrained on every event after the held-out evaluation.
    """
    from pipeline import cold_start, evaluate, promote, split, train

    if getattr(args, "reuse_split", False):
        print("== split == (reusing the processed split on disk)")
    else:
        print("== split ==")
        split.split(test_ratio=args.test_ratio, since=args.since, rule=args.test_rule)
    print("\n== train ==")
    train_data, _, meta = split.load_split()
    _, _, metadata = train.train(args.model, train_data, meta, version=args.version,
                                 allow_missing_metadata=args.allow_missing_metadata,
                                 pop_weight=args.pop_weight)
    print("\n== evaluate ==")
    result = evaluate.evaluate(args.model, version=metadata["version"])
    if args.model not in promote.SERVING_FILES or args.no_promote:
        return result

    if args.all_data:
        print("\n== train (all data) ==")
        train_data, meta = split.load_all_data(since=args.since)
        _, _, metadata = train.train(args.model, train_data, meta,
                                     version=metadata["version"] + "-all",
                                     allow_missing_metadata=args.allow_missing_metadata,
                                     pop_weight=metadata.get("pop_weight"))
    cold_version = None
    if not args.no_cold_start:
        print("\n== cold-start ==")
        _, _, cold_md = cold_start.train_cold_start(train_data, meta, version=metadata["version"])
        cold_version = cold_md["version"]
    print("\n== promote ==")
    bundle, _ = promote.promote(args.model, version=metadata["version"],
                                cold_start_version=cold_version,
                                with_cold_start=not args.no_cold_start, evaluation=result)
    return bundle


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    for step, help_text in STEPS.items():
        module = importlib.import_module(f"pipeline.{MODULES.get(step, step)}")
        p = sub.add_parser(step, help=help_text)
        module.add_arguments(p)
        # A module whose run() returns the process exit code says so (youth-audit: 1 = FAIL).
        p.set_defaults(func=module.run, exit_code=getattr(module, "RUN_RETURNS_EXIT_CODE", False))

    p = sub.add_parser("run", help="split -> train -> evaluate -> cold-start -> promote")
    p.add_argument("--model", choices=["a", "b", "c", "popularity"], default="b")
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--since", default=None)
    p.add_argument("--test-rule", choices=["m1", "unseen"], default="m1")
    p.add_argument("--version", default=None)
    p.add_argument("--all-data", action="store_true",
                   help="After evaluating on the split, retrain on every event and promote that")
    p.add_argument("--no-cold-start", action="store_true")
    p.add_argument("--no-promote", action="store_true")
    p.add_argument("--allow-missing-metadata", action="store_true")
    p.add_argument("--reuse-split", action="store_true",
                   help="Do not re-split: train on the processed split already on disk (the "
                        "one `tune` was run on)")
    p.add_argument("--pop-weight", type=float, default=None,
                   help="Model B popularity weight (default: tuned for this split, else the model default)")
    p.set_defaults(func=run_all)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = args.func(args)
    return result if getattr(args, "exit_code", False) else 0


if __name__ == "__main__":
    sys.exit(main())
