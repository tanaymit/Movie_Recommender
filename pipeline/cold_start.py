"""
Cold-start step: fit the shared self-description recommender
(models/cold_start.py) on the same training data as the candidate model.

    python -m pipeline cold-start [--version V] [--all-data]
        [--settings evaluation/results/cold_start/selection.json]

Output: <data>/models/cold_start/<version>/model.pkl (ColdStartRecommender.save
format, loaded by serving as cold_start.pkl) + metadata.json.

The settings (weight, dislike weight, ...) were selected on validation in M1
(scripts/evaluate_cold_start.py) and are read from the committed selection
file, so this step never tunes on test data.
"""

import argparse
import json
import os
import time
from collections import Counter

from pipeline import config
from pipeline.train import save_version

KEY = "cold_start"
DEFAULT_SETTINGS = os.path.join(config.REPO_ROOT, "evaluation", "results", "cold_start",
                                "selection.json")


def read_movies(path):
    """Movie API records from JSON lines (also accepts {"data": {...}} wrapper rows)."""
    movies = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            row = row.get("data", row) if isinstance(row, dict) else row
            if isinstance(row, dict) and "id" in row:
                movies.append(row)
    return movies


def training_counts(train_data):
    """
    Distinct training users per movie (ratings and watches together), leaving out pairs our
    recommendations caused (train_data["rec_attributed"], pipeline/feedback.py).
    """
    exclude = train_data.get("rec_attributed") or ()
    pairs = {(str(u), str(m)) for key in ("ratings", "watches") for u, m, _ in train_data.get(key, [])
             if (str(u), str(m)) not in exclude}
    return Counter(m for _, m in pairs), len(pairs)


def read_settings(path=DEFAULT_SETTINGS):
    with open(path) as f:
        return json.load(f)["settings"]


def fit(train_data, movies, settings):
    """Fit and return (model, info). Pure: no files."""
    from models.cold_start import ColdStartRecommender
    counts, pairs = training_counts(train_data)
    start = time.perf_counter()
    model = ColdStartRecommender(**settings).fit(movies, counts)
    info = {"training_seconds": round(time.perf_counter() - start, 3),
            "movies": len(model.movie_ids), "unique_user_movie_pairs": pairs,
            "settings": settings}
    return model, info


def train_cold_start(train_data, split_meta=None, movies_path=None, settings_path=None,
                     models_root=None, version=None):
    """Fit on train_data and save a versioned artifact. Returns (model, dir, metadata)."""
    split_meta = split_meta or {}
    movies_path = movies_path or config.raw_path("movies.jsonl")
    if not os.path.exists(movies_path):
        raise FileNotFoundError(f"Cold start needs movie metadata at {movies_path}; "
                                f"run `python -m pipeline fetch movies --from-data`")
    settings_path = settings_path or DEFAULT_SETTINGS
    model, info = fit(train_data, read_movies(movies_path), read_settings(settings_path))
    out_dir, metadata = save_version(
        os.path.join(models_root or config.models_dir(), KEY), version, model.save, {
            "model": KEY,
            "model_name": "Cold start (self-descriptions)",
            "model_class": "models.cold_start.ColdStartRecommender",
            "training_cutoff": split_meta.get("cutoff_time"),
            "test_rule": split_meta.get("test_rule"),
            "all_data": bool(split_meta.get("all_data")),
            "data_end": split_meta.get("data_end"),
            "settings_file": os.path.relpath(settings_path, config.REPO_ROOT)
            if settings_path.startswith(config.REPO_ROOT) else settings_path,
            **info,
        })
    print(f"Saved cold-start model ({info['movies']:,} movies) to {out_dir}")
    return model, out_dir, metadata


def add_arguments(parser):
    parser.add_argument("--version", default=None, help="Default: current UTC timestamp")
    parser.add_argument("--settings", default=None, help=f"Default: {DEFAULT_SETTINGS}")
    parser.add_argument("--all-data", action="store_true",
                        help="Fit on every event (production), not just the train window")
    parser.add_argument("--since", default=None)


def run(args):
    from pipeline.train import load_training_data
    train_data, meta = load_training_data(args.all_data, args.since)
    return train_cold_start(train_data, meta, settings_path=args.settings, version=args.version)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the shared cold-start model")
    add_arguments(parser)
    run(parser.parse_args(argv))
