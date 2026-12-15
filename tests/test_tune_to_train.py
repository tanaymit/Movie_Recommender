"""M3: `tune` result is consumed by `train` (Model B pop_weight), keyed to the split."""

import json
import os

import pytest

from pipeline import __main__ as cli
from pipeline import config, promote, split, train, tune
from tests.conftest import CUTOFF


@pytest.fixture
def processed(data_dir):
    split.split()
    return split.load_split()


def write_tuning(cutoff=None, pop_weight=0.75, model="b", since=None, best=True, path=None):
    result = {"model": model, "generated_at": "2026-11-15T00:00:00+00:00",
              "split": {"training_window_cutoff": cutoff or CUTOFF, "since": since},
              "best": {"pop_weight": pop_weight, "ndcg@20": 0.41, "coverage@20": 0.01,
                       "personalization": 0.35} if best else None}
    path = path or config.tuning_path(model)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f)
    return path


def test_grid_contains_the_candidates_between_half_and_one():
    assert {0.5, 0.6, 0.75, 1.0} <= set(tune.B_WEIGHTS)


def test_tune_writes_the_copy_train_reads(data_dir, tmp_path, monkeypatch):
    split.split()
    monkeypatch.setattr(tune, "tune_b", lambda fit, val, max_users: {
        "grid": [], "best": {"pop_weight": 0.6}, "validation_users": len(val)})
    out = tmp_path / "elsewhere" / "b.json"
    tune.main(["--model", "b", "--output", str(out)])
    assert out.exists() and os.path.exists(config.tuning_path("b"))
    pop, info = train.tuned_pop_weight("b", split.load_split()[2])
    assert pop == 0.6, info


def test_train_uses_the_tuned_value_and_records_it(processed):
    train_data, _, meta = processed
    write_tuning(pop_weight=0.75)
    model, out_dir, md = train.train("b", train_data, meta, version="v1")
    assert model.pop_weight == 0.75
    assert md["pop_weight"] == 0.75 and md["pop_weight_source"] == "tuned"
    assert md["params"]["pop_weight"] == 0.75
    assert md["pop_weight_tuning"]["validation"]["personalization"] == 0.35
    assert json.load(open(os.path.join(out_dir, "metadata.json")))["pop_weight"] == 0.75


def test_explicit_value_beats_the_tuning_result(processed):
    train_data, _, meta = processed
    write_tuning(pop_weight=0.75)
    model, _, md = train.train("b", train_data, meta, version="v1", pop_weight=0.25)
    assert model.pop_weight == 0.25
    assert md["pop_weight_source"] == "explicit" and md["pop_weight"] == 0.25


def test_without_tuning_the_model_default_is_used(processed):
    train_data, _, meta = processed
    model, _, md = train.train("b", train_data, meta, version="v1")
    assert model.pop_weight == 1.0
    assert md["pop_weight"] == 1.0 and md["pop_weight_source"] == "default"


@pytest.mark.parametrize("kwargs", [
    {"cutoff": "2020-01-01 00:00:00"},     # tuned on another split
    {"since": "2026-01-01"},               # another event window
    {"model": "c"},                        # another model's result
    {"best": False},                       # nothing met the personalization floor
])
def test_stale_or_unusable_tuning_is_ignored(processed, kwargs):
    train_data, _, meta = processed
    write_tuning(path=config.tuning_path("b"), **kwargs)
    model, _, md = train.train("b", train_data, meta, version="v1")
    assert model.pop_weight == 1.0 and md["pop_weight_source"] == "default"


def test_corrupt_tuning_file_is_ignored(processed):
    train_data, _, meta = processed
    os.makedirs(os.path.dirname(config.tuning_path("b")), exist_ok=True)
    open(config.tuning_path("b"), "w").write("{not json")
    _, _, md = train.train("b", train_data, meta, version="v1")
    assert md["pop_weight_source"] == "default"


def test_other_models_record_no_pop_weight(processed):
    train_data, _, meta = processed
    write_tuning(pop_weight=0.75)
    _, _, md = train.train("popularity", train_data, meta, version="v1")
    assert "pop_weight" not in md


def test_cli_train_flag_and_run_reuse_split(processed, data_dir):
    write_tuning(pop_weight=0.6)
    cli.main(["run", "--model", "b", "--version", "r1", "--no-promote", "--reuse-split"])
    md = json.load(open(data_dir / "models" / "b" / "r1" / "metadata.json"))
    assert md["pop_weight"] == 0.6 and md["pop_weight_source"] == "tuned"
    cli.main(["train", "--model", "b", "--version", "r2", "--pop-weight", "0.5"])
    md = json.load(open(data_dir / "models" / "b" / "r2" / "metadata.json"))
    assert md["pop_weight"] == 0.5 and md["pop_weight_source"] == "explicit"


def test_bundle_metadata_records_pop_weight(processed, data_dir, monkeypatch):
    train_data, _, meta = processed
    write_tuning(pop_weight=0.75)
    _, _, md = train.train("b", train_data, meta, version="v1")
    monkeypatch.setattr(promote, "check_bundle", lambda *a, **k: {})
    bundle, bmd = promote.promote("b", version="v1", with_cold_start=False, with_profiles=False,
                                  bundle_version="v1", set_current=False)
    saved = json.load(open(os.path.join(bundle, "metadata.json")))
    assert saved["pop_weight"] == 0.75 and saved["pop_weight_source"] == "tuned"
    assert saved["model"]["pop_weight"] == 0.75


def test_health_metadata_exposes_pop_weight(tmp_path):
    from serving import model_loader
    (tmp_path / "metadata.json").write_text(json.dumps({
        "version": "v1", "pop_weight": 0.75, "pop_weight_source": "tuned", "model": "b",
        "data": {"dropped": True}}))
    assert model_loader.read_metadata(str(tmp_path)) == {
        "version": "v1", "pop_weight": 0.75, "pop_weight_source": "tuned", "model": "b"}
