"""
Promote step: turn a trained model version (+ a cold-start version) into a
serving bundle that serving/model_loader.py loads as-is.

    python -m pipeline promote --model b [--version V] [--cold-start-version V]
                               [--no-cold-start] [--bundle-version V]

Output: <data>/models/serving/<bundle version>/
    model_b_content.pkl   (or model_a_als.pkl) the file name the loader looks for
    cold_start.pkl        COLD_START_MODEL_PATH defaults to $MODEL_DIR/cold_start.pkl
    metadata.json         bundle version, sources, offline evaluation, sha256s
    profiles.sqlite       preloaded cold-start profiles, if <data>/raw/users.jsonl exists
                          (serving looks here before calling the User API)
    VERSION               one line; /health reports it as model_version
<data>/models/serving/current -> <bundle version>   (relative symlink)

Serving runs with MODEL_DIR=<data>/models/serving/<version> (or .../current).

Atomicity: the bundle is assembled in a hidden temp dir next to the target,
checked by loading every artifact, then renamed into place over a freshly
claimed empty directory, so a reader never sees a half-written bundle. The
`current` link is repointed by renaming a new symlink over it (os.replace).
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile

from pipeline import config
from pipeline.train import (ARTIFACT, METADATA, build_model, create_version_dir, latest_version,
                            model_dir, now_iso, read_metadata, validate_version)

SERVING = "serving"
CURRENT = "current"
VERSION_FILE = "VERSION"
# Must match serving/model_loader.py (_load_model_a / _load_model_b / config).
SERVING_FILES = {"a": "model_a_als.pkl", "b": "model_b_content.pkl"}
COLD_START_FILE = "cold_start.pkl"
PROFILES_FILE = "profiles.sqlite"   # Must match serving/config.py (COLD_START_PROFILES_DB default).


def serving_root(models_root=None):
    return os.path.join(models_root or config.models_dir(), SERVING)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(key, version, models_root):
    """Version dir for key: the given version or the newest complete one."""
    if version:
        path = os.path.join(model_dir(key, models_root), validate_version(version))
        if not os.path.isfile(os.path.join(path, METADATA)):
            raise FileNotFoundError(f"No complete version {version!r} of {key!r} at {path}")
        return path
    path = latest_version(key, models_root)
    if path is None:
        raise FileNotFoundError(f"No trained version of {key!r}; run the train/cold-start step")
    return path


# Degenerate-model gate (red-team R06): a model that serves (nearly) the
# same list to everyone must not be promoted, whatever its NDCG.
MIN_PERSONALIZATION = 0.1
GATE_SAMPLE_USERS = 200
MIN_GATE_USERS = 20          # fewer known users (toy data): gate reported as skipped


class PromotionCheckError(ValueError):
    """The bundle would serve something degenerate or inconsistent; nothing was published."""


def sample_known_users(model, n=GATE_SAMPLE_USERS, seed=0):
    users = sorted(map(str, getattr(model, "user2idx", None) or {}))
    random.Random(seed).shuffle(users)
    return users[:n]


def degenerate_check(model, k=20, min_personalization=MIN_PERSONALIZATION):
    """
    Personalization and coverage over a fixed sample of known users. Raises
    PromotionCheckError if the lists are (nearly) identical or together use
    fewer than 2k distinct movies. Returns the measured values.
    """
    from evaluation.eval_harness import measure_beyond_accuracy
    users = sample_known_users(model)
    if len(users) < MIN_GATE_USERS:
        print(f"Promotion gate: only {len(users)} known users, personalization check skipped")
        return {"checked": False, "known_users_sampled": len(users)}
    catalog = len(getattr(model, "movie_ids", None) or []) or 1
    m = measure_beyond_accuracy(model, users, catalog, k=k)
    result = {"checked": True, "known_users_sampled": len(users),
              "personalization": round(float(m["personalization"]), 4),
              "distinct_items_recommended": int(m["distinct_items_recommended"]),
              f"coverage@{k}": round(float(m[f"coverage@{k}"]), 4)}
    min_distinct = min(2 * k, catalog)
    print(f"Promotion gate: personalization {result['personalization']:.3f} "
          f"(min {min_personalization}), {result['distinct_items_recommended']} distinct items "
          f"over {len(users)} known users (min {min_distinct})")
    if m["personalization"] < min_personalization:
        raise PromotionCheckError(
            f"model is not personalized: personalization {m['personalization']:.3f} < "
            f"{min_personalization} over {len(users)} known users (everyone gets nearly the "
            f"same list); refusing to promote")
    if m["distinct_items_recommended"] < min_distinct:
        raise PromotionCheckError(
            f"model recommends only {m['distinct_items_recommended']} distinct movies to "
            f"{len(users)} known users (min {min_distinct}); refusing to promote")
    return result


def check_bundle(bundle_dir, key, with_cold_start, min_personalization=MIN_PERSONALIZATION):
    """
    Load every artifact the way serving does, ask for one list each, and run
    the degenerate-model gate. Returns the gate measurements.
    """
    model = build_model(key)
    model.load(os.path.join(bundle_dir, SERVING_FILES[key]))
    if not model.recommend("1", n=20) and not getattr(model, "popular_movies", None):
        raise ValueError("promoted model returns no recommendations")
    checks = degenerate_check(model, min_personalization=min_personalization)
    if with_cold_start:
        from models.cold_start import ColdStartRecommender
        cold = ColdStartRecommender.load(os.path.join(bundle_dir, COLD_START_FILE))
        if not cold.recommend(None, n=20):
            raise ValueError("promoted cold-start model returns no recommendations")
    return checks


def cold_start_mismatch(src_md, cold_md):
    """Why a cold-start version does not belong to the model's run ('' if it does)."""
    reasons = []
    for field in ("training_cutoff", "test_rule", "all_data"):
        if cold_md.get(field) != src_md.get(field):
            reasons.append(f"{field} {cold_md.get(field)!r} != model's {src_md.get(field)!r}")
    model_end = (src_md.get("data") or {}).get("data_end")
    if model_end and cold_md.get("data_end") and cold_md["data_end"] != model_end:
        reasons.append(f"data_end {cold_md['data_end']!r} != model's {model_end!r}")
    return "; ".join(reasons)


def resolve_cold_start(src_md, cold_start_version, models_root):
    """The requested cold start, else the one named like the model version, else the newest."""
    if cold_start_version:
        return resolve("cold_start", cold_start_version, models_root)
    same = os.path.join(model_dir("cold_start", models_root), src_md["version"])
    if os.path.isfile(os.path.join(same, METADATA)):
        return same
    return resolve("cold_start", None, models_root)


def point_current(root, version):
    """Atomically repoint root/current -> version (relative symlink)."""
    tmp = os.path.join(root, f".{CURRENT}-{os.getpid()}")
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(version, tmp)
    os.replace(tmp, os.path.join(root, CURRENT))


def promote(key="b", version=None, cold_start_version=None, with_cold_start=True,
            bundle_version=None, models_root=None, evaluation=None, set_current=True,
            allow_stale_cold_start=False, min_personalization=MIN_PERSONALIZATION,
            with_profiles=True, users_path=None):
    """
    Build and publish a serving bundle. Returns (bundle_dir, metadata).

    Raises PromotionCheckError (nothing published, `current` untouched) if the
    model is degenerate or the cold start was trained on a different run
    (pass allow_stale_cold_start to bundle it anyway).

    With with_profiles, the bundle also gets profiles.sqlite built from
    users_path (default <data>/raw/users.jsonl) when that file exists; a
    bundle without it is still valid and serving falls back to the API.
    """
    if key not in SERVING_FILES:
        raise ValueError(f"model {key!r} is not servable (serving loads {sorted(SERVING_FILES)})")
    src = resolve(key, version, models_root)
    src_md = read_metadata(src)
    cold_src = resolve_cold_start(src_md, cold_start_version, models_root) \
        if with_cold_start else None
    cold_md = read_metadata(cold_src) if cold_src else None
    mismatch = cold_start_mismatch(src_md, cold_md) if cold_md else ""
    if mismatch:
        msg = (f"cold start {cold_md['version']} is not from model {src_md['version']}'s run "
               f"({mismatch})")
        if not allow_stale_cold_start:
            raise PromotionCheckError(
                f"{msg}. Re-run `python -m pipeline cold-start --version {src_md['version']}`, "
                f"or pass --allow-stale-cold-start / --no-cold-start deliberately.")
        print(f"WARNING: {msg}; bundling it anyway (--allow-stale-cold-start)")
    if evaluation is None and os.path.exists(os.path.join(src, "evaluation.json")):
        with open(os.path.join(src, "evaluation.json")) as f:
            evaluation = json.load(f)

    root = serving_root(models_root)
    os.makedirs(root, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".tmp-", dir=root)
    try:
        files = {SERVING_FILES[key]: os.path.join(src, src_md.get("artifact", ARTIFACT))}
        if cold_src:
            files[COLD_START_FILE] = os.path.join(cold_src, cold_md.get("artifact", ARTIFACT))
        for name, path in files.items():
            shutil.copy2(path, os.path.join(tmp, name))
        from pipeline.cost import load_license_costs
        movie_path = config.raw_path("movies.jsonl")
        if os.path.isfile(movie_path):
            costs = load_license_costs(movie_path)
            if costs:
                cost_path = os.path.join(tmp, "costs.json")
                with open(cost_path, "w") as f:
                    json.dump(costs, f, sort_keys=True, allow_nan=False)
                files["costs.json"] = cost_path
        checks = check_bundle(tmp, key, bool(cold_src), min_personalization)
        users_path = users_path or config.raw_path("users.jsonl")
        if with_profiles and os.path.isfile(users_path):
            from pipeline.profiles_db import build_profiles_db
            built = build_profiles_db(users_path, os.path.join(tmp, PROFILES_FILE))
            print(f"Bundled {built['loaded']} preloaded profiles ({built['bytes'] / 1e6:.1f} MB)")
            files[PROFILES_FILE] = os.path.join(tmp, PROFILES_FILE)

        # Claim the final name (mkdir is exclusive, suffix on collision), then
        # rename the finished bundle over that empty directory in one step.
        final, bundle_version = create_version_dir(root, bundle_version or src_md["version"])
        metadata = {
            "version": bundle_version,
            "created_at": now_iso(),
            "rec_model": key,
            "files": {name: {"sha256": sha256(os.path.join(tmp, name)),
                             "bytes": os.path.getsize(os.path.join(tmp, name))}
                      for name in sorted(files)},
            "model": src_md,
            "training_data": src_md.get("training_data"),
            "pop_weight": src_md.get("pop_weight"),
            "pop_weight_source": src_md.get("pop_weight_source"),
            "cold_start": cold_md,
            "promotion_checks": {**checks, "cold_start_mismatch": mismatch or None},
            "evaluation": evaluation and {k: evaluation.get(k) for k in
                                          ("version", "accuracy", "segments", "beyond_accuracy",
                                           "test_rule", "training_cutoff")},
        }
        with open(os.path.join(tmp, METADATA), "w") as f:
            json.dump(metadata, f, indent=2)
        with open(os.path.join(tmp, VERSION_FILE), "w") as f:
            f.write(bundle_version + "\n")
        # The container runs as uid 10001 and mounts the bundle read-only:
        # copy2 keeps the source mode (0600 under a strict umask) and mkdtemp
        # creates the directory 0700, so state the modes explicitly.
        for name in os.listdir(tmp):
            os.chmod(os.path.join(tmp, name), 0o644)
        os.chmod(tmp, 0o755)
        os.rename(tmp, final)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp)

    if set_current:
        point_current(root, bundle_version)
    print(f"Promoted {src_md['model_name']} {src_md['version']}"
          + (f" + cold start {cold_md['version']}" if cold_md else "")
          + f" -> {final}" + (" (current)" if set_current else ""))
    print(f"Serve with MODEL_DIR={final} REC_MODEL={key}")
    return final, metadata


def current_bundle(models_root=None):
    """Path the `current` link points to, or None."""
    link = os.path.join(serving_root(models_root), CURRENT)
    return os.path.realpath(link) if os.path.islink(link) else None


def add_arguments(parser):
    parser.add_argument("--model", choices=sorted(SERVING_FILES), default="b")
    parser.add_argument("--version", default=None, help="Model version (default: newest)")
    parser.add_argument("--cold-start-version", default=None, help="Default: newest")
    parser.add_argument("--no-cold-start", action="store_true",
                        help="Bundle without cold_start.pkl (cold users get the model's fallback)")
    parser.add_argument("--bundle-version", default=None, help="Default: the model version")
    parser.add_argument("--no-current", action="store_true",
                        help="Do not repoint serving/current")
    parser.add_argument("--no-profiles-db", action="store_true",
                        help="Do not bundle profiles.sqlite (built from <data>/raw/users.jsonl)")
    parser.add_argument("--allow-stale-cold-start", action="store_true",
                        help="Bundle a cold start whose cutoff/run differs from the model's")
    parser.add_argument("--min-personalization", type=float, default=MIN_PERSONALIZATION,
                        help=f"Refuse models below this personalization over a sample of "
                             f"known users (default {MIN_PERSONALIZATION})")


def run(args):
    return promote(args.model, version=args.version, cold_start_version=args.cold_start_version,
                   with_cold_start=not args.no_cold_start, bundle_version=args.bundle_version,
                   set_current=not args.no_current,
                   allow_stale_cold_start=args.allow_stale_cold_start,
                   min_personalization=args.min_personalization,
                   with_profiles=not args.no_profiles_db)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Publish a serving bundle")
    add_arguments(parser)
    run(parser.parse_args(argv))
