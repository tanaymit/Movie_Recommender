"""Youth data audit: a model passes only if neither it nor its training data holds a
user under 18, of unknown age, or from the regulator's sample."""

import json
import pickle

import pytest

from pipeline import youth_audit
from pipeline.__main__ import main as cli_main

AGES = [{"user_id": 1, "age": 30}, {"user_id": 2, "age": 12}, {"user_id": 3, "age": 45},
        {"user_id": 5, "age": None}]
TRAIN = {"ratings": [("1", "heat+1995", 8.0)], "watches": [("3", "alien+1979", 40.0)]}
TEST = {"ratings": [("3", "heat+1995", 9.0)], "watches": []}


def make_bundle(path, users, text_users=(), filtered=True, train=TRAIN, serving=True):
    path.mkdir(parents=True)
    state = {"user2idx": {u: i for i, u in enumerate(users)},
             "user_text": {u: "likes films" for u in text_users}}
    (path / ("model_b_content.pkl" if serving else "model.pkl")).write_bytes(pickle.dumps(state))
    td = {"processed_inputs": {k: {"sha256": v}
                               for k, v in youth_audit.processed_hashes(train).items()},
          "split": {"youth_filter": {"enabled": True, "version": "youth-data-1"}} if filtered else {}}
    md = {"version": path.name, "model": {"training_data": td}} if serving \
        else {"version": path.name, "model": "b", "training_data": td}
    (path / "metadata.json").write_text(json.dumps(md))
    return path


@pytest.fixture
def inputs(tmp_path):
    users = tmp_path / "users.jsonl"
    users.write_text("".join(json.dumps(u) + "\n" for u in AGES))
    sample = tmp_path / "sample.csv"
    sample.write_text("user_id,age\n2,12\n7,9\n")
    return youth_audit.load_ages(str(users)), youth_audit.load_sample(str(sample)), users, sample


def test_compliant_model_passes(tmp_path, inputs):
    ages, sample, _, _ = inputs
    r = youth_audit.audit_bundle(make_bundle(tmp_path / "v1", ["1", "3"], ["1"]), ages, sample)
    assert r["verdict"] == "PASS" and r["reasons"] == []
    assert r["model_training_users"] == {"users": 2, "regulator_sample": 0, "minors": 0,
                                         "unknown_age": 0, "sample_examples": []}


def test_minor_in_the_model_fails_and_names_only_sample_ids(tmp_path, inputs):
    ages, sample, _, _ = inputs
    r = youth_audit.audit_bundle(make_bundle(tmp_path / "v1", ["1", "2", "5", "9"]), ages, sample)
    assert r["verdict"] == "FAIL"
    c = r["model_training_users"]
    # 2: a minor from the sample; 5: age None; 9: no profile at all.
    assert (c["regulator_sample"], c["minors"], c["unknown_age"]) == (1, 1, 2)
    assert c["sample_examples"] == ["2"]


def test_stored_self_description_of_a_minor_fails(tmp_path, inputs):
    ages, sample, _, _ = inputs
    r = youth_audit.audit_bundle(make_bundle(tmp_path / "v1", ["1"], text_users=["2"]), ages, sample)
    assert r["verdict"] == "FAIL"
    assert any(x.startswith("model_stored_self_descriptions") for x in r["reasons"])


def test_model_without_a_recorded_filter_fails_even_if_clean(tmp_path, inputs):
    ages, sample, _, _ = inputs
    r = youth_audit.audit_bundle(make_bundle(tmp_path / "v1", ["1"], filtered=False), ages, sample)
    assert r["verdict"] == "FAIL" and "no youth filter recorded" in r["reasons"][0]


def test_training_files_are_checked_only_if_they_are_the_models_inputs(tmp_path, inputs):
    ages, sample, _, _ = inputs
    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "train_data.pkl").write_bytes(pickle.dumps(TRAIN))
    (proc / "test_data.pkl").write_bytes(pickle.dumps(TEST))
    r = youth_audit.audit_bundle(make_bundle(tmp_path / "v1", ["1", "3"]), ages, sample, str(proc))
    assert r["verdict"] == "PASS"
    assert r["training_files"]["checked"] and r["training_files"]["train"]["users"] == 2

    other = {"ratings": [("2", "heat+1995", 8.0)], "watches": []}     # a minor's rating
    (proc / "train_data.pkl").write_bytes(pickle.dumps(other))
    r = youth_audit.audit_bundle(make_bundle(tmp_path / "v2", ["1", "3"]), ages, sample, str(proc))
    assert r["training_files"]["checked"] is False and "not this model's inputs" in r["training_files"]["why"]

    r = youth_audit.audit_bundle(make_bundle(tmp_path / "v3", ["1", "3"], train=other),
                                 ages, sample, str(proc))
    assert r["verdict"] == "FAIL" and r["training_files"]["train"]["minors"] == 1


def test_scan_covers_serving_bundles_and_model_dirs(tmp_path, inputs):
    ages, sample, _, _ = inputs
    make_bundle(tmp_path / "models" / "serving" / "v-good", ["1"])
    make_bundle(tmp_path / "models" / "b" / "v-bad", ["2"], serving=False)
    (tmp_path / "models" / "serving" / "current").symlink_to("v-good")
    rows = youth_audit.scan(str(tmp_path / "models"), ages, sample)
    assert [(r["dir"], r["verdict"]) for r in rows] == [("serving/v-good", "PASS"), ("b/v-bad", "FAIL")]


def test_cli_exit_code_is_1_on_fail_and_0_on_pass(tmp_path, inputs):
    _, _, users, sample = inputs
    good = make_bundle(tmp_path / "good", ["1"])
    bad = make_bundle(tmp_path / "bad", ["2"])
    out = tmp_path / "report.json"
    assert cli_main(["youth-audit", "--bundle", str(good), "--users", str(users),
                     "--sample", str(sample), "--output", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "PASS"
    assert cli_main(["youth-audit", "--bundle", str(bad), "--users", str(users),
                     "--sample", str(sample)]) == 1
