"""
Train step: train one model on the processed split and save a versioned
artifact.

    python -m pipeline train --model b [--version 20261021T120000Z]
    python -m pipeline train --model b --all-data   # production: train + test window

Output: <data>/models/<model>/<version>/
    model.pkl       exactly what <Model>.save() writes, so <Model>().load()
                    (and serving/model_loader.py) reads it unchanged
    metadata.json   version, created_at, model, training cutoff, test rule,
                    data counts, git commit; written LAST, so a directory
                    without it is an incomplete (crashed) version

Model B's pop_weight: --pop-weight, else the tuning result for this split
(<data>/processed/tuning_b.json, ignored unless its split cutoff matches), else
the model default; metadata.json records pop_weight and pop_weight_source.

Versions are UTC timestamps by default; an explicit --version must match
[A-Za-z0-9._-]+ (no path separators, no "..", no leading dot). Version
directories are created with mkdir(exist_ok=False); on a collision a -2,
-3, ... suffix is added. latest_version() orders by metadata created_at,
not by name, so a hand-picked name like "hotfix" cannot shadow newer runs.
"""

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone

from pipeline import config
from pipeline.split import load_all_data, load_split

ARTIFACT = "model.pkl"
METADATA = "metadata.json"
MODEL_KEYS = ("a", "b", "c", "popularity")


def build_model(key):
    """Fresh, untrained model for a key, with the hyperparameters we ship."""
    if key == "a":
        from models.model_a.collaborative_filtering import CollaborativeFilteringALS
        return CollaborativeFilteringALS(factors=64, iterations=15, regularization=0.05)
    if key == "b":
        from models.model_b.content_based import ContentBasedRecommender
        return ContentBasedRecommender()
    if key == "c":
        from models.model_c.hybrid_lightfm import HybridLightFM
        return HybridLightFM()
    if key == "popularity":
        from models.popularity import PopularityBaseline
        return PopularityBaseline()
    raise ValueError(f"unknown model key: {key!r} (expected one of {MODEL_KEYS})")


VERSION_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$", re.ASCII)
# Models whose training reads <data>/raw/movies.jsonl (genres, overviews).
NEEDS_MOVIE_METADATA = ("b", "c")


def new_version(now=None):
    now = now or datetime.now(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ")


def validate_version(version):
    """Return version if it is a safe directory name, else raise ValueError."""
    if not isinstance(version, str) or not VERSION_RE.match(version) \
            or ".." in version or version.startswith("."):
        raise ValueError(f"invalid version {version!r}: use [A-Za-z0-9._-]+, "
                         f"no '..' and no leading '.'")
    return version


def create_version_dir(parent, version):
    """
    Atomically claim parent/<version> (mkdir exist_ok=False). On a collision
    try <version>-2, -3, ... Returns (path, version actually used).
    """
    validate_version(version)
    os.makedirs(parent, exist_ok=True)
    for n in range(1, 1000):
        candidate = version if n == 1 else f"{version}-{n}"
        path = os.path.join(parent, candidate)
        try:
            os.mkdir(path)
            return path, candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"too many versions named {version!r} in {parent}")


def now_iso():
    # Microseconds so two versions created in the same second still order.
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def git_commit(repo=config.REPO_ROOT):
    """(commit hash, dirty?) of the code that trained the model; (None, None) outside git."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                                text=True, check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=repo, capture_output=True, text=True, check=True,
                               timeout=10).stdout.strip() != ""
        return commit, dirty
    except Exception:
        return None, None


def model_params(model):
    """Scalar constructor-style attributes (factors, pop_weight, ...) for the record."""
    return {k: v for k, v in vars(model).items()
            if not k.startswith("_") and isinstance(v, (bool, int, float, str))}


def model_dir(key, models_root=None):
    return os.path.join(models_root or config.models_dir(), key)


def read_metadata(version_dir):
    with open(os.path.join(version_dir, METADATA)) as f:
        return json.load(f)


def complete_versions(root):
    """[(created_at, name, path)] of complete versions under root, oldest first."""
    if not os.path.isdir(root):
        return []
    out = []
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if name.startswith(".") or not os.path.isfile(os.path.join(path, METADATA)):
            continue
        try:
            md = read_metadata(path)
        except (OSError, ValueError):
            continue
        out.append((md.get("created_at") or md.get("trained_at") or "", name, path))
    return sorted(out)


def latest_version(key, models_root=None):
    """Most recently created complete version directory of a model, or None."""
    versions = complete_versions(model_dir(key, models_root))
    return versions[-1][2] if versions else None


def save_version(parent, version, save_artifact, metadata):
    """
    Claim a version directory, let save_artifact(path) write the artifact,
    then write metadata.json last (its presence marks the version complete).
    Returns (version_dir, metadata) with version/created_at filled in.
    """
    out_dir, version = create_version_dir(parent, version or new_version())
    save_artifact(os.path.join(out_dir, ARTIFACT))
    commit, dirty = git_commit()
    metadata = {
        "version": version,
        "created_at": now_iso(),
        **metadata,
        "artifact": ARTIFACT,
        "artifact_bytes": os.path.getsize(os.path.join(out_dir, ARTIFACT)),
        "git_commit": commit,
        "git_dirty": dirty,
    }
    tmp = os.path.join(out_dir, METADATA + ".tmp")
    with open(tmp, "w") as f:
        json.dump(metadata, f, indent=2)
    os.replace(tmp, os.path.join(out_dir, METADATA))
    return out_dir, metadata


def check_movie_metadata(key):
    """Models B/C need movies.jsonl; without it they quietly become popularity."""
    path = config.raw_path("movies.jsonl")
    if key in NEEDS_MOVIE_METADATA and (not os.path.exists(path) or os.path.getsize(path) == 0):
        raise FileNotFoundError(
            f"Model {key} needs movie metadata at {path}. Run `python -m pipeline fetch "
            f"movies --from-data`, or pass --allow-missing-metadata for a test run.")


def _same_time(a, b):
    try:
        return datetime.fromisoformat(str(a)) == datetime.fromisoformat(str(b))
    except ValueError:
        return False


def tuned_pop_weight(key, split_meta, path=None):
    """
    (pop_weight, info) from the tuning result of THIS split, else (None, why).

    The result is only trusted when it was tuned on the split being trained:
    same model, same training-window cutoff, same --since. A stale file from
    another split (or from before a re-split) is ignored rather than applied.
    """
    path = path or config.tuning_path(key)
    if not os.path.isfile(path):
        return None, f"no tuning result at {path}"
    try:
        with open(path) as f:
            result = json.load(f)
        split = result["split"]
        best = result.get("best")
    except (OSError, ValueError, KeyError, TypeError):
        return None, f"unreadable tuning result {path}"
    cutoff = (split_meta or {}).get("cutoff_time")
    if result.get("model") != key:
        return None, f"tuning result {path} is for model {result.get('model')!r}"
    if not cutoff or not _same_time(split.get("training_window_cutoff"), cutoff):
        return None, (f"tuning result {path} is for split cutoff "
                      f"{split.get('training_window_cutoff')}, this split is {cutoff}")
    if (split.get("since") or None) != ((split_meta or {}).get("since") or None):
        return None, f"tuning result {path} used a different --since"
    if not best or not isinstance(best.get("pop_weight"), (int, float)):
        return None, f"tuning result {path} found no setting meeting the personalization floor"
    return float(best["pop_weight"]), {
        "path": path, "generated_at": result.get("generated_at"),
        "training_window_cutoff": split.get("training_window_cutoff"),
        "validation": {k: best.get(k) for k in ("ndcg@20", "coverage@20", "personalization")}}


def resolve_pop_weight(key, split_meta, explicit=None):
    """
    Model B's pop_weight: (value or None, source, detail). Order: an explicit
    value, the tuning result for this split, else (None = the model default).
    """
    if key != "b":
        return None, None, None
    if explicit is not None:
        return float(explicit), "explicit", None
    value, info = tuned_pop_weight(key, split_meta)
    if value is not None:
        return value, "tuned", info
    return None, "default", info


def train(key, train_data, split_meta=None, models_root=None, version=None,
          allow_missing_metadata=False, pop_weight=None):
    """Train and save. Returns (model, version_dir, metadata).

    Model B's pop_weight comes from, in order: `pop_weight` (explicit), the
    tuning result for this split, the model default; the choice and its source
    are recorded in metadata.json.
    """
    split_meta = split_meta or {}
    if version is not None:
        validate_version(version)
    if not allow_missing_metadata:
        check_movie_metadata(key)

    model = build_model(key)
    chosen, source, detail = resolve_pop_weight(key, split_meta, pop_weight)
    if chosen is not None:
        model.pop_weight = chosen
    if source:
        print(f"Model B pop_weight {getattr(model, 'pop_weight', None)} (source: {source})"
              + (f" [{detail}]" if source == "default" and detail else ""))
    print(f"Training {model.name()} on {len(train_data['ratings']):,} ratings / "
          f"{len(train_data['watches']):,} watch pairs...")
    from pipeline.provenance import training_identity
    identity = training_identity(train_data, split_meta)
    start = time.time()
    model.train(train_data)
    seconds = time.time() - start

    users = {u for k in ("ratings", "watches") for u, _, _ in train_data[k]}
    movies = {m for k in ("ratings", "watches") for _, m, _ in train_data[k]}
    out_dir, metadata = save_version(model_dir(key, models_root), version, model.save, {
        "model": key,
        "model_name": model.name(),
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "training_data": identity,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_cutoff": split_meta.get("cutoff_time"),
        "test_rule": split_meta.get("test_rule"),
        "all_data": bool(split_meta.get("all_data")),
        "training_seconds": round(seconds, 3),
        "data": {
            "train_ratings": len(train_data["ratings"]),
            "train_watch_pairs": len(train_data["watches"]),
            "train_users": len(users),
            "train_movies": len(movies),
            "test_ratings": split_meta.get("test_ratings"),
            "since": split_meta.get("since"),
            "data_end": split_meta.get("data_end"),
        },
        "params": model_params(model),
        **({"pop_weight": model.pop_weight, "pop_weight_source": source,
            "pop_weight_tuning": detail if source != "explicit" else None}
           if source else {}),
    })
    print(f"Saved {out_dir} ({seconds:.1f}s training)")
    return model, out_dir, metadata


def add_arguments(parser):
    parser.add_argument("--model", choices=MODEL_KEYS, default="b")
    parser.add_argument("--version", default=None, help="Default: current UTC timestamp")
    parser.add_argument("--all-data", action="store_true",
                        help="Production build: train on every event (train + test window); "
                             "the result cannot be evaluated offline")
    parser.add_argument("--since", default=None, help="With --all-data: only events at/after this")
    parser.add_argument("--allow-missing-metadata", action="store_true",
                        help="Train B/C even if movies.jsonl is missing (tests only)")
    parser.add_argument("--pop-weight", type=float, default=None,
                        help="Model B popularity weight. Default: the tuning result for this "
                             "split (python -m pipeline tune --model b), else the model default")


def load_training_data(all_data=False, since=None):
    """(train_data, meta) from the processed split, or from all raw events."""
    if all_data:
        return load_all_data(since=since)
    train_data, _, meta = load_split()
    return train_data, meta


def run(args):
    train_data, meta = load_training_data(args.all_data, args.since)
    return train(args.model, train_data, meta, version=args.version,
                 allow_missing_metadata=args.allow_missing_metadata,
                 pop_weight=args.pop_weight)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a model and save a versioned artifact")
    add_arguments(parser)
    run(parser.parse_args(argv))
