"""Youth data compliance (M4 incident): no events of users under 18 or of unknown age
reach training or evaluation, and the filter is recorded for the audit."""

import json
import shutil

import pandas as pd
import pytest

from pipeline import compliance
from pipeline.split import load_raw, load_split, split
from tests.conftest import USERS
from tests.test_retrain_gate import env, run_script  # noqa: F401  (env is a fixture)


@pytest.fixture
def youth_on(monkeypatch):
    monkeypatch.setenv("TEAM24_YOUTH_FILTER", "1")


def frames():
    ratings = pd.DataFrame({"user_id": ["1", "2", "3", "1"], "movie_id": list("abcd")})
    watches = pd.DataFrame({"user_id": ["2", "9", "4"], "movie_id": list("xyz")})
    return {"ratings": ratings, "watches": watches}


def write_users(path, users):
    path.write_text("".join(json.dumps(u) + "\n" for u in users) + "not json\n")


def test_minors_and_unknown_ages_are_removed_adults_kept(tmp_path, youth_on):
    users = tmp_path / "users.jsonl"
    write_users(users, [{"user_id": 1, "age": 30}, {"user_id": 2, "age": 17},
                        {"user_id": 9, "age": 18}, {"user_id": 4, "age": None}])
    out, info, excluded = compliance.exclude_minors(frames(), str(users))
    assert set(out["ratings"]["user_id"]) == {"1"}           # 2: 17, 3: no profile
    assert set(out["watches"]["user_id"]) == {"9"}           # 18 is an adult; 4: age None
    assert excluded == {"2", "3", "4"}
    assert (info["excluded_minors"], info["excluded_unknown_age"]) == (1, 2)
    assert info["rows"] == {"ratings": {"before": 4, "removed": 2},
                            "watches": {"before": 3, "removed": 2}}
    assert info["enabled"] and info["version"] == compliance.FILTER_VERSION
    assert info["excluded_users_sha256"] == compliance.ids_digest({"4", "3", "2"})
    assert len(info["users_file_sha256"]) == 64


def test_ages_that_are_not_integers_do_not_count_as_adult():
    for age in (None, "30", 17, 30.0, True):
        assert not compliance.is_adult(age), age
    assert compliance.is_adult(18) and compliance.is_adult(90)


def test_no_user_ages_refuses_instead_of_training_on_everyone(tmp_path, youth_on):
    with pytest.raises(compliance.ComplianceError):
        compliance.exclude_minors(frames(), str(tmp_path / "missing.jsonl"))


def test_disabled_filter_passes_data_through_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("TEAM24_YOUTH_FILTER", "0")
    out, info, excluded = compliance.exclude_minors(frames(), str(tmp_path / "missing.jsonl"))
    assert len(out["ratings"]) == 4 and excluded == set() and info["enabled"] is False


def test_filter_is_on_unless_explicitly_disabled(monkeypatch):
    monkeypatch.delenv("TEAM24_YOUTH_FILTER", raising=False)
    assert compliance.enabled()


def test_load_raw_applies_the_filter(data_dir, youth_on):
    """The fixture's user 2 is 9 years old; users 3-8 have no profile."""
    ratings, watches, info = load_raw(str(data_dir / "raw"))
    adults = {str(u["user_id"]) for u in USERS if u["age"] >= 18}
    assert set(ratings["user_id"]) <= adults and set(watches["user_id"]) <= adults
    assert info["youth_filter"]["excluded_minors"] == 1


def test_split_has_no_minor_in_train_or_test_and_records_the_filter(data_dir, youth_on):
    meta = split()
    train, test, saved = load_split()
    users = {u for part in (train, test) for key in ("ratings", "watches")
             for u, _, _ in part.get(key, [])}
    assert users and users <= {"1", "9"}
    assert saved["youth_filter"]["enabled"] and meta["youth_filter"]["excluded_minors"] == 1


def test_model_b_keeps_self_descriptions_of_adults_only(data_dir, youth_on):
    from models.model_b.content_based import ContentBasedRecommender
    text = ContentBasedRecommender()._load_user_text()
    assert set(text) == {"1", "9"}                            # not user 2 (age 9)


def test_regulator_sample_users_are_all_minors_in_the_committed_file():
    """The 200-user sample from the regulator's letter, kept as incident evidence."""
    sample = pd.read_csv("evaluation/results/m4/youth_incident/regulator_sample_under18.csv",
                         dtype={"user_id": str})
    assert len(sample) == 200 and sample["user_id"].is_unique
    assert sample["age"].between(8, 17).all()


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("curl") is None,
                    reason="bash/curl not available")
class TestRetrainRefusesUnfilteredData:
    def test_retrain_stops_before_training_when_the_split_is_not_filtered(self, env):
        r = run_script(env, "--first-deploy",
                       extra_env={"FAKE_YOUTH_ENABLED": "0", "TEAM24_YOUTH_FILTER": "1"})
        assert r.returncode == 1, r.stdout + r.stderr
        assert "not youth-filtered; refusing to train" in r.stdout
        calls = env.calls.read_text().splitlines()
        assert any(c.startswith("split") for c in calls)
        assert not any(c.startswith(("tune", "run")) for c in calls)

    def test_retrain_records_the_filter_in_the_evidence(self, env):
        r = run_script(env, "--first-deploy", extra_env={"TEAM24_YOUTH_FILTER": "1"})
        assert r.returncode == 0, r.stdout + r.stderr
        assert "youth filter: 3 minors + 1 unknown-age users excluded" in r.stdout
        (evid,) = (env.data / "updates").glob("*/youth_filter.json")
        assert json.loads(evid.read_text())["enabled"] is True

    def test_retrain_does_not_deploy_a_model_that_fails_the_youth_audit(self, env):
        r = run_script(env, "--first-deploy",
                       extra_env={"FAKE_AUDIT_FAIL": "1", "TEAM24_YOUTH_FILTER": "1"})
        assert r.returncode == 1, r.stdout + r.stderr
        assert "youth data audit FAILED" in r.stdout and "not deploying" in r.stdout
        calls = env.calls.read_text().splitlines()
        assert any(c.startswith("youth-audit --bundle") for c in calls)
        assert not any(c.startswith("promote") for c in calls)

    def test_retrain_audits_the_new_model_before_the_gate(self, env):
        r = run_script(env, "--first-deploy", extra_env={"TEAM24_YOUTH_FILTER": "1"})
        assert r.returncode == 0, r.stdout + r.stderr
        assert "youth data audit: PASS" in r.stdout
        calls = env.calls.read_text().splitlines()
        audit = next(c for c in calls if c.startswith("youth-audit"))
        assert "--processed" in audit and calls.index(audit) > calls.index(
            next(c for c in calls if c.startswith("run ")))
