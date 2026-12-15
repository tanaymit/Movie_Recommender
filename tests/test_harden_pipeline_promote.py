"""Red-team R06 regressions for pipeline/promote.py: degenerate models and stale cold starts."""

import json
import os
import random
import subprocess
import sys

import pytest

from pipeline import cold_start, config, promote, split, train

GENRES = ["Drama", "Comedy", "Horror"]
WORDS = ["love", "war", "ghost", "heist", "space"]


def write_raw(root, ratings):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(1)
    (raw / "movies.jsonl").write_text("".join(
        json.dumps({"id": f"m{i}", "title": f"movie {i}",
                    "genres": [{"name": rnd.choice(GENRES)}],
                    "overview": f"plot {i} {rnd.choice(WORDS)} {rnd.choice(WORDS)}"}) + "\n"
        for i in range(300)))
    (raw / "ratings.csv").write_text("timestamp,user_id,movie_id,rating\n" + "".join(
        f"2026-10-01T{h:02d}:{m:02d}:00,{u},{mid},{r}\n" for h, m, u, mid, r in ratings))


def normal_ratings(n=1000, seed=1):
    rnd = random.Random(seed)
    return [(i // 100, i % 60, i % 200, f"m{rnd.randrange(300)}", rnd.randint(1, 10))
            for i in range(n)]


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TEAM24_DATA_DIR", str(tmp_path))
    return tmp_path


def train_version(version, cold=True):
    split.split()
    train_data, _, meta = split.load_split()
    train.train("b", train_data, meta, version=version)
    if cold:
        cold_start.train_cold_start(train_data, meta, version=version)


def test_same_list_for_everyone_is_not_promoted(raw_dir):
    """R06a: everyone rated the same movie -> personalization 0.0, promote used to succeed."""
    write_raw(raw_dir, [(i // 100, i % 60, i, "m0", 9) for i in range(1000)])
    train_version("same")
    with pytest.raises(promote.PromotionCheckError, match="not personalized"):
        promote.promote("b", version="same")
    assert not os.path.exists(raw_dir / "models" / "serving" / "current")
    assert os.listdir(raw_dir / "models" / "serving") == []
    # `python -m pipeline promote` exits non-zero, so retrain_and_deploy.sh stops.
    proc = subprocess.run([sys.executable, "-m", "pipeline", "promote", "--model", "b",
                           "--version", "same"], cwd=config.REPO_ROOT, capture_output=True,
                          text=True, env={**os.environ, "TEAM24_DATA_DIR": str(raw_dir)})
    assert proc.returncode != 0 and "PromotionCheckError" in proc.stderr


def test_normal_model_passes_and_records_the_checks(raw_dir):
    write_raw(raw_dir, normal_ratings())
    train_version("ok")
    _, md = promote.promote("b", version="ok")
    checks = md["promotion_checks"]
    assert checks["checked"] and checks["personalization"] >= promote.MIN_PERSONALIZATION
    assert checks["distinct_items_recommended"] >= 40 and checks["cold_start_mismatch"] is None


def test_stale_cold_start_from_an_older_run_is_refused(raw_dir):
    """R06c: ingest->split->train->promote without cold-start bundled an old run's model."""
    write_raw(raw_dir, normal_ratings())
    train_version("old")
    more = normal_ratings() + [(23, i % 60, i, f"m{i % 300}", 8) for i in range(2000)]
    write_raw(raw_dir, more)
    train_version("new", cold=False)
    with pytest.raises(promote.PromotionCheckError, match="training_cutoff"):
        promote.promote("b", version="new")
    assert not os.path.exists(raw_dir / "models" / "serving" / "current")
    _, md = promote.promote("b", version="new", allow_stale_cold_start=True)
    assert md["cold_start"]["version"] == "old" and md["promotion_checks"]["cold_start_mismatch"]


def test_cold_start_named_like_the_model_is_preferred(raw_dir):
    write_raw(raw_dir, normal_ratings())
    train_version("v1")
    train_data, _, meta = split.load_split()
    cold_start.train_cold_start(train_data, meta, version="zz-newer")   # newer, same cutoff
    _, md = promote.promote("b", version="v1")
    assert md["cold_start"]["version"] == "v1"
