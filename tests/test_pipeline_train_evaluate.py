"""Versioned training artifacts, offline evaluation and the CLI entry point."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from pipeline import __main__ as cli
from pipeline import config, evaluate, split, train
from tests.conftest import CUTOFF


@pytest.fixture
def processed(data_dir):
    split.split()
    return split.load_split()


def test_build_model_keys():
    assert train.build_model("popularity").name() == "Popularity Baseline"
    assert train.build_model("b").name() == "Content-Based (TF-IDF)"
    assert train.build_model("a").factors == 64
    with pytest.raises(ValueError):
        train.build_model("z")


def test_new_version_is_sortable_utc():
    v = train.new_version(datetime(2026, 10, 21, 9, 5, 7, tzinfo=timezone.utc))
    assert v == "20261021T090507Z"


def test_git_commit_outside_repo(tmp_path):
    assert train.git_commit(str(tmp_path)) == (None, None)


def test_train_saves_artifact_and_metadata(processed, data_dir):
    train_data, _, meta = processed
    model, out_dir, md = train.train("b", train_data, meta, version="v1")
    assert out_dir == str(data_dir / "models" / "b" / "v1")
    saved = json.loads(open(os.path.join(out_dir, "metadata.json")).read())
    assert saved == md
    assert md["version"] == "v1" and md["model"] == "b"
    assert md["training_cutoff"] == CUTOFF
    assert md["data"]["train_ratings"] == 8 and md["data"]["train_watch_pairs"] == 2
    assert md["test_rule"] == "m1"
    assert md["params"]["pop_weight"] == 1.0
    assert md["git_commit"] is None or len(md["git_commit"]) == 40
    assert md["artifact_bytes"] == os.path.getsize(os.path.join(out_dir, "model.pkl"))
    # Versions are never overwritten: a collision gets a suffix.
    _, out2, md2 = train.train("b", train_data, meta, version="v1")
    assert md2["version"] == "v1-2" and out2.endswith("v1-2")


def test_artifact_is_the_plain_model_save_format(processed):
    """serving/model_loader.py does ContentBasedRecommender().load(path) on this file."""
    from models.model_b.content_based import ContentBasedRecommender
    train_data, _, meta = processed
    model, out_dir, _ = train.train("b", train_data, meta, version="v1")
    loaded = ContentBasedRecommender()
    loaded.load(os.path.join(out_dir, "model.pkl"))
    assert loaded.recommend("3") == model.recommend("3")


def test_latest_version_ignores_incomplete(processed, data_dir):
    train_data, _, meta = processed
    assert train.latest_version("popularity") is None
    train.train("popularity", train_data, meta, version="20260101T000000Z")
    train.train("popularity", train_data, meta, version="20260201T000000Z")
    os.makedirs(data_dir / "models" / "popularity" / "20260301T000000Z")  # crashed mid-train
    assert train.latest_version("popularity").endswith("20260201T000000Z")


def test_evaluate_latest_version(processed):
    train_data, _, meta = processed
    train.train("popularity", train_data, meta, version="v1")
    result = evaluate.evaluate("popularity")
    assert result["version"] == "v1"
    assert result["accuracy"]["num_users_evaluated"] == 2     # m1 keeps (2, shrek)
    assert result["test_rule"] == "m1"
    assert set(result["segments"]) == {"cold_start", "light", "heavy"}
    assert result["beyond_accuracy"]["personalization"] == 0.0
    assert os.path.exists(os.path.join(config.models_dir(), "popularity", "v1", "evaluation.json"))


def test_evaluate_rejects_model_from_another_split(processed, data_dir):
    train_data, _, meta = processed
    train.train("popularity", train_data, {**meta, "cutoff_time": "2020-01-01 00:00:00"},
                version="old")
    with pytest.raises(ValueError, match="cutoff"):
        evaluate.evaluate("popularity", version="old")


def test_evaluate_rejects_model_from_another_test_rule(processed):
    train_data, _, meta = processed
    train.train("popularity", train_data, {**meta, "test_rule": "unseen"}, version="u")
    with pytest.raises(ValueError, match="test rule"):
        evaluate.evaluate("popularity", version="u")


def test_evaluate_missing_version(data_dir):
    with pytest.raises(FileNotFoundError):
        evaluate.evaluate("b")


def test_evaluate_model_without_movie_ids_uses_train_catalog(toy_train):
    from models.popularity import PopularityBaseline
    m = PopularityBaseline()
    m.train(toy_train)
    assert evaluate.catalog_size(m, toy_train) == 6
    out = evaluate.evaluate_model(m, toy_train, {"ratings": [("9", "heat+1995", 8.0)]})
    assert out["accuracy"]["hit_rate@20"] == 1.0


def test_cli_run_split_train_evaluate(data_dir, capsys):
    assert cli.main(["run", "--model", "popularity", "--version", "v1"]) == 0
    out_dir = data_dir / "models" / "popularity" / "v1"
    assert (out_dir / "metadata.json").exists() and (out_dir / "evaluation.json").exists()
    assert "== evaluate ==" in capsys.readouterr().out


def test_cli_individual_steps(data_dir):
    cli.main(["split"])
    cli.main(["train", "--model", "popularity", "--version", "v2"])
    cli.main(["evaluate", "--model", "popularity", "--output", str(data_dir / "e.json")])
    assert json.loads((data_dir / "e.json").read_text())["version"] == "v2"


def test_cli_requires_a_step():
    with pytest.raises(SystemExit):
        cli.main([])


def test_python_dash_m_entry_point():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-m", "pipeline", "--help"], cwd=repo,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "evaluate" in out.stdout


def test_config_env_overrides(monkeypatch, tmp_path):
    for var in ("TEAM24_DATA_DIR", "TEAM24_API_URL", "KAFKA_BOOTSTRAP", "KAFKA_TOPIC"):
        monkeypatch.delenv(var, raising=False)
    assert config.data_dir() == os.path.join(config.REPO_ROOT, "data")
    assert config.api_url() == "http://128.2.220.241:8080"
    assert config.kafka_bootstrap() == "localhost:9092"
    assert config.kafka_topic() == "movielog24"
    monkeypatch.setenv("TEAM24_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TEAM24_API_URL", "http://h:1/")
    monkeypatch.setenv("KAFKA_BOOTSTRAP", "k:2")
    monkeypatch.setenv("KAFKA_TOPIC", "t")
    assert config.raw_path("x.csv") == str(tmp_path / "raw" / "x.csv")
    assert config.processed_dir() == str(tmp_path / "processed")
    assert config.models_dir() == str(tmp_path / "models")
    assert config.api_url() == "http://h:1"
    assert (config.kafka_bootstrap(), config.kafka_topic()) == ("k:2", "t")
    assert config.results_dir().endswith(os.path.join("evaluation", "results"))


@pytest.mark.parametrize("bad", ["", "..", "../x", "a/b", "a\\b", ".hidden", "v 1", "x" * 65,
                                 "v1..2", "\u0661"])
def test_invalid_version_names_rejected(bad):
    with pytest.raises(ValueError):
        train.validate_version(bad)


def test_valid_version_names():
    for ok in ("20261021T090507Z", "v1", "hotfix-2.1_b"):
        assert train.validate_version(ok) == ok


def test_train_rejects_bad_version_before_training(processed):
    train_data, _, meta = processed
    with pytest.raises(ValueError):
        train.train("popularity", train_data, meta, version="../../etc")


def test_create_version_dir_is_exclusive(tmp_path):
    p1, v1 = train.create_version_dir(str(tmp_path), "v")
    p2, v2 = train.create_version_dir(str(tmp_path), "v")
    assert (v1, v2) == ("v", "v-2") and os.path.isdir(p1) and os.path.isdir(p2)


def test_latest_version_orders_by_created_at_not_name(processed):
    train_data, _, meta = processed
    train.train("popularity", train_data, meta, version="zzz-old")
    train.train("popularity", train_data, meta, version="aaa-new")
    assert train.latest_version("popularity").endswith("aaa-new")


def test_b_requires_movie_metadata(processed, data_dir):
    train_data, _, meta = processed
    os.remove(data_dir / "raw" / "movies.jsonl")
    with pytest.raises(FileNotFoundError, match="movie metadata"):
        train.train("b", train_data, meta)
    with pytest.warns(RuntimeWarning):
        train.train("b", train_data, meta, allow_missing_metadata=True)


def test_all_data_training_uses_test_window_and_cannot_be_evaluated(processed):
    train.main(["--model", "popularity", "--all-data", "--version", "prod"])
    md = train.read_metadata(train.latest_version("popularity"))
    assert md["all_data"] is True and md["training_cutoff"] is None
    assert md["data"]["train_ratings"] == 11          # all ratings, test window included
    assert md["data"]["train_watch_pairs"] == 4       # incl. the post-cutoff session
    with pytest.raises(ValueError, match="all data"):
        evaluate.evaluate("popularity", version="prod")
