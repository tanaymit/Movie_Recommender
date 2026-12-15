"""Fit the cold-start model on processed training data with saved settings.

Wrapper around pipeline/cold_start.py, kept for deploy_service.sh and the M1
docs: writes one unversioned file (+ <output>.json). For a versioned artifact
that `python -m pipeline promote` can bundle, use `python -m pipeline cold-start`.
"""
import argparse
import json
from pathlib import Path
import pickle

from pipeline import config
from pipeline.cold_start import fit, read_movies, read_settings


def train(train_path, movies_path, settings_path, output):
    with open(train_path, "rb") as f:
        data = pickle.load(f)
    model, info = fit(data, read_movies(movies_path), read_settings(settings_path))
    model.save(output)
    result = dict(info, disk_bytes=Path(output).stat().st_size,
                  source_train=str(train_path), output=str(output))
    Path(str(output)+".json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path(config.processed_dir(), "train_data.pkl"))
    parser.add_argument("--movies", type=Path, default=Path(config.raw_path("movies.jsonl")))
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(config.models_dir(), "cold_start.pkl"))
    args = parser.parse_args()
    train(args.train, args.movies, args.settings, args.output)
