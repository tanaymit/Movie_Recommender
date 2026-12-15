"""
Team 24 learning pipeline.

One module per step, each importable and runnable on its own:

    parsing   Kafka log line -> typed event (pure)
    ingest    Kafka -> <data>/raw/ratings.csv, watches.csv
    fetch     User/Movie API -> <data>/raw/users.jsonl, movies.jsonl
    data      shared loaders, watch aggregation, relevance rule
    split     raw CSVs -> time-based train/test split in <data>/processed/
    tune      hyperparameter selection on a validation window of train
    train     train one model -> <data>/models/<model>/<version>/
    evaluate  offline metrics for a trained version (evaluation/eval_harness.py)

Entry point: python -m pipeline <step> [args]  (see pipeline/__main__.py).

Keep this file free of imports: models/ import pipeline.config, and the
serving image should not need pandas/Kafka just for that.
"""
