"""Cold-start step, serving bundles and the full `run` (pipeline -> serving bridge)."""

import json
import os
import pickle

import pytest

from pipeline import __main__ as cli
from pipeline import cold_start, promote, split, train
from serving.config import ServingConfig
from serving.model_loader import load_recommender


@pytest.fixture
def processed(data_dir):
    split.split()
    return split.load_split()


@pytest.fixture
def trained(processed):
    train_data, _, meta = processed
    _, _, md = train.train("b", train_data, meta, version="v1")
    _, _, cmd = cold_start.train_cold_start(train_data, meta, version="v1")
    return md, cmd


def serve(bundle):
    """Load a bundle exactly the way the container does (MODEL_DIR=<bundle>)."""
    return load_recommender(ServingConfig.from_env({
        "MODEL_DIR": str(bundle), "REC_MODEL": "b", "COLD_START_API_URL": "",
        "COLD_START_USERS_PATH": ""}))


def test_cold_start_step_writes_versioned_artifact(processed, data_dir):
    train_data, _, meta = processed
    model, out_dir, md = cold_start.train_cold_start(train_data, meta, version="c1")
    assert out_dir == str(data_dir / "models" / "cold_start" / "c1")
    assert md["model"] == "cold_start" and md["training_cutoff"] == meta["cutoff_time"]
    assert md["settings"]["weight"] == 0.25         # from the committed selection.json
    from models.cold_start import ColdStartRecommender
    loaded = ColdStartRecommender.load(os.path.join(out_dir, "model.pkl"))
    assert loaded.recommend({"self_description_likes": "horror"}, n=3)


def test_cold_start_needs_movies(processed, data_dir):
    os.remove(data_dir / "raw" / "movies.jsonl")
    train_data, _, meta = processed
    with pytest.raises(FileNotFoundError):
        cold_start.train_cold_start(train_data, meta)


def test_read_movies_skips_bad_lines_and_unwraps(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"id": "a"}\n\nnot json\n{"data": {"id": "b"}}\n{"title": "no id"}\n[1]\n')
    assert [m["id"] for m in cold_start.read_movies(str(p))] == ["a", "b"]


def test_train_cold_start_script_wrapper(processed, data_dir, tmp_path):
    from scripts.train_cold_start import train as script_train
    out = tmp_path / "cold.pkl"
    script_train(data_dir / "processed" / "train_data.pkl", data_dir / "raw" / "movies.jsonl",
                 cold_start.DEFAULT_SETTINGS, out)
    assert out.exists() and json.loads((tmp_path / "cold.pkl.json").read_text())["movies"] > 0


def test_promote_writes_exact_serving_layout(trained, data_dir):
    bundle, md = promote.promote("b", with_profiles=False)
    assert bundle == str(data_dir / "models" / "serving" / "v1")
    assert sorted(os.listdir(bundle)) == ["VERSION", "cold_start.pkl", "metadata.json",
                                          "model_b_content.pkl"]
    assert open(os.path.join(bundle, "VERSION")).read() == "v1\n"
    assert md["rec_model"] == "b" and md["model"]["version"] == "v1"
    assert md["files"]["model_b_content.pkl"]["sha256"] == promote.sha256(
        os.path.join(bundle, "model_b_content.pkl"))
    link = data_dir / "models" / "serving" / "current"
    assert os.readlink(link) == "v1"                 # relative, so it survives a bind mount
    assert promote.current_bundle() == bundle
    assert not [n for n in os.listdir(data_dir / "models" / "serving") if n.startswith(".")]


def test_promote_bundles_profiles_db_when_users_exist(trained, data_dir):
    import sqlite3
    bundle, md = promote.promote("b")
    db = os.path.join(bundle, "profiles.sqlite")
    assert sorted(os.listdir(bundle)) == ["VERSION", "cold_start.pkl", "metadata.json",
                                          "model_b_content.pkl", "profiles.sqlite"]
    assert md["files"]["profiles.sqlite"]["sha256"] == promote.sha256(db)
    assert oct(os.stat(db).st_mode & 0o777) == "0o644"
    rows = sqlite3.connect(db).execute("SELECT user_id FROM profiles ORDER BY user_id").fetchall()
    assert rows == [("1",), ("2",), ("9",)]
    # Serving picks it up from MODEL_DIR without any configuration.
    rec = serve(bundle)
    assert rec.profiles.db is not None and rec.profiles.get("1")["self_description_likes"]


def test_promote_without_users_file_has_no_profiles_db(trained, data_dir):
    os.remove(data_dir / "raw" / "users.jsonl")
    bundle, md = promote.promote("b")
    assert "profiles.sqlite" not in os.listdir(bundle) and "profiles.sqlite" not in md["files"]


def test_bundle_loads_in_serving(trained):
    bundle, _ = promote.promote("b")
    rec = serve(bundle)
    info = rec.info()
    assert info["status"] == "ok" and info["model_version"] == "v1"
    assert info["cold_start"]["enabled"] is True
    known = rec.recommend("1")                       # user 1 rated alien/the thing
    assert known and "alien+1979" not in known
    assert rec.recommend("424242")                   # unknown -> cold start
    assert rec.is_cold("424242") and not rec.is_cold("1")


def test_promote_again_gets_suffix_and_moves_current(trained, data_dir):
    first, _ = promote.promote("b")
    second, md = promote.promote("b")
    assert md["version"] == "v1-2" and second.endswith("v1-2")
    assert os.readlink(data_dir / "models" / "serving" / "current") == "v1-2"
    assert os.path.isdir(first)                       # old bundle kept for rollback
    third, _ = promote.promote("b", bundle_version="manual", set_current=False)
    assert os.readlink(data_dir / "models" / "serving" / "current") == "v1-2"


def test_failed_check_leaves_no_bundle_and_keeps_current(trained, data_dir, monkeypatch):
    promote.promote("b")

    def broken(*args):
        raise ValueError("bad artifact")

    monkeypatch.setattr(promote, "check_bundle", broken)
    with pytest.raises(ValueError):
        promote.promote("b", bundle_version="next")
    root = data_dir / "models" / "serving"
    assert sorted(os.listdir(root)) == ["current", "v1"]
    assert os.readlink(root / "current") == "v1"


def test_check_bundle_rejects_corrupt_artifact(trained, data_dir):
    path = data_dir / "models" / "b" / "v1" / "model.pkl"
    path.write_bytes(pickle.dumps({"not": "a model"}))
    with pytest.raises(Exception):
        promote.promote("b")
    assert not (data_dir / "models" / "serving" / "current").exists()


def test_promote_without_cold_start(processed):
    train_data, _, meta = processed
    train.train("b", train_data, meta, version="v1")
    bundle, md = promote.promote("b", with_cold_start=False)
    assert "cold_start.pkl" not in os.listdir(bundle) and md["cold_start"] is None
    assert serve(bundle).info()["cold_start"]["enabled"] is False


def test_promote_rejects_unservable_and_missing(processed):
    with pytest.raises(ValueError):
        promote.promote("popularity")
    with pytest.raises(FileNotFoundError):
        promote.promote("b")
    with pytest.raises(ValueError):
        promote.promote("b", version="../x")


def test_run_model_b_ends_with_servable_bundle(data_dir):
    bundle = cli.run_all(cli.build_parser().parse_args(["run", "--model", "b", "--version", "r1"]))
    assert os.path.basename(bundle) == "r1"
    md = json.loads(open(os.path.join(bundle, "metadata.json")).read())
    assert md["evaluation"]["accuracy"]["num_users_evaluated"] == 2
    assert md["model"]["test_rule"] == "m1"
    assert serve(os.path.join(data_dir, "models", "serving", "current")).info()["model_version"] == "r1"


def test_run_all_data_promotes_the_full_data_model(data_dir):
    cli.main(["run", "--model", "b", "--version", "r2", "--all-data"])
    md = json.loads((data_dir / "models" / "serving" / "current" / "metadata.json").read_text())
    assert md["model"]["version"] == "r2-all" and md["model"]["all_data"] is True
    assert md["cold_start"]["all_data"] is True
    assert md["evaluation"]["version"] == "r2"       # offline numbers from the held-out run
    assert md["model"]["data"]["train_ratings"] == 11


def test_promote_and_cold_start_cli(processed, data_dir):
    train_data, _, meta = processed
    train.train("b", train_data, meta, version="v9")
    cli.main(["cold-start", "--version", "c9"])
    cli.main(["promote", "--model", "b", "--cold-start-version", "c9", "--no-current"])
    assert (data_dir / "models" / "serving" / "v9" / "cold_start.pkl").exists()
    assert not (data_dir / "models" / "serving" / "current").exists()
