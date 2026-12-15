"""M3 scheduled updates: freshness, experiment guard, carry-over, evidence (scripts/retrain_guard.py)."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from tests.test_retrain_gate import FAKE_PYTHON, FakeHealth, REPO, SCRIPT

sys.path.insert(0, os.path.join(REPO, "scripts"))
import retrain_guard as guard  # noqa: E402

REGISTRY = os.path.join(REPO, "docs", "m3", "experiments")
E1_ENV = ["EXPERIMENT_NAME=e1_cold_start", "EXPERIMENT_SALT=2026-11-15", "EXPERIMENT_SCOPE=cold",
          "EXPERIMENT_VARIANTS=no_self_description:20,self_description:80"]


def inspect_json(env=E1_ENV, labels=None, mounts=None):
    labels = {"team24.request_log_dir": "/shared/request-log",
              "team24.profiles_dir": "/data/profiles"} if labels is None else labels
    return {"Config": {"Env": ["PATH=/usr/bin", *env], "Labels": labels}, "Mounts": mounts or []}


def at(text):
    return guard.parse_time(text)


def decide(info, now, state="ok", **kw):
    kw.setdefault("registry_dir", REGISTRY)
    return guard.decide_experiment(state, info, at(now), **kw)


class TestExperimentGuard:
    def test_registered_e1_horizon_is_the_real_end_time(self):
        reg = json.load(open(os.path.join(REGISTRY, "e1_cold_start.json")))
        assert reg["ends_at"] == "2026-11-16T04:51:30Z" and reg["salt"] == "2026-11-15"

    def test_refuses_before_the_horizon(self):
        code, rec, _ = decide(inspect_json(), "2026-11-16T03:00:00Z")
        assert code == guard.EXIT_EXPERIMENT and rec["verdict"] == "REFUSED" and rec["active"]
        assert rec["ends_at"] == "2026-11-16T04:51:30+00:00"

    def test_allows_after_the_horizon(self):
        code, rec, _ = decide(inspect_json(), "2026-11-16T11:30:00Z")
        assert code == 0 and rec["verdict"] == "CLEAR" and not rec["active"]

    def test_flag_allows_during_the_experiment(self):
        code, rec, carry = decide(inspect_json(), "2026-11-16T03:00:00Z", allow=True)
        assert code == 0 and rec["verdict"] == "ALLOWED" and "--env" in carry

    def test_unknown_horizon_counts_as_active(self):
        env = ["EXPERIMENT_NAME=some_new_experiment", "EXPERIMENT_VARIANTS=a:50,b:50"]
        code, rec, _ = decide(inspect_json(env), "2030-01-01T00:00:00Z")
        assert code == guard.EXIT_EXPERIMENT and "no end time" in rec["reason"]

    def test_registry_for_another_salt_is_not_trusted(self):
        env = [e if "SALT" not in e else "EXPERIMENT_SALT=other" for e in E1_ENV]
        code, rec, _ = decide(inspect_json(env), "2026-11-20T00:00:00Z")
        assert code == guard.EXIT_EXPERIMENT and "salt" in rec["horizon_source"]

    def test_live_env_horizon_and_override(self):
        env = ["EXPERIMENT_NAME=x", "EXPERIMENT_ENDS_AT=2026-12-01T00:00:00Z"]
        assert decide(inspect_json(env), "2026-11-30T00:00:00Z")[0] == guard.EXIT_EXPERIMENT
        assert decide(inspect_json(env), "2026-12-01T00:00:01Z")[0] == 0
        assert decide(inspect_json(env), "2026-11-30T00:00:00Z", ends_at="2026-11-29T00:00:00Z")[0] == 0

    def test_no_experiment_means_clear(self):
        code, rec, carry = decide(inspect_json(["EXPERIMENT_NAME="]), "2026-11-16T03:00:00Z")
        assert code == 0 and not rec["active"]
        assert "--env" not in carry and "--request-log-dir" in carry

    def test_absent_container_is_clear_and_error_fails_closed(self):
        assert decide(None, "2026-11-16T03:00:00Z", state="absent")[0] == 0
        code, rec, _ = decide("permission denied", "2026-11-16T03:00:00Z", state="error")
        assert code == guard.EXIT_UNKNOWN and rec["verdict"] == "UNKNOWN"
        assert decide("boom", "2026-11-16T03:00:00Z", state="error", allow=True)[0] == 0

    def test_ended_experiment_is_not_carried_but_the_dirs_are(self):
        code, rec, carry = decide(inspect_json(), "2026-11-16T11:30:00Z")
        assert code == 0 and "--env" not in carry and not rec["experiment_env_carried"]
        assert rec["reason"] == ("experiment e1_cold_start ended at 2026-11-16T04:51:30+00:00; "
                                 "not carried over")
        assert rec["experiment_env"]["EXPERIMENT_NAME"] == "e1_cold_start"   # what was live, for the record
        assert carry[carry.index("--request-log-dir") + 1] == "/shared/request-log"
        assert carry[carry.index("--profiles-dir") + 1] == "/data/profiles"

    def test_keep_ended_experiment_carries_it_anyway(self):
        _, rec, carry = decide(inspect_json(), "2026-11-16T11:30:00Z", keep_ended=True)
        assert "--env" in carry and rec["experiment_env_carried"] and "anyway" in rec["reason"]

    def test_active_experiment_with_allow_carries_env_unchanged(self):
        code, rec, carry = decide(inspect_json(), "2026-11-16T03:00:00Z", allow=True)
        assert code == 0 and rec["experiment_env_carried"]
        assert [carry[i + 1] for i, a in enumerate(carry) if a == "--env"] == sorted(E1_ENV)

    def test_refused_run_carries_nothing_it_will_deploy(self):
        code, rec, _ = decide(inspect_json(), "2026-11-16T03:00:00Z")
        assert code == guard.EXIT_EXPERIMENT and not rec["experiment_env_carried"]

    def test_safety_filter_env_is_always_carried(self):
        """M4 safety: a retrain must never silently switch the age filter off."""
        env = ["EXPERIMENT_NAME=", "SAFETY_FILTER=1", "SAFETY_RESTRICTED_MOVIES=/profiles/r.json"]
        code, rec, carry = decide(inspect_json(env), "2026-12-02T11:30:00Z")
        assert code == 0 and rec["safety_env"] == {"SAFETY_FILTER": "1",
                                                   "SAFETY_RESTRICTED_MOVIES": "/profiles/r.json"}
        assert [carry[i + 1] for i, a in enumerate(carry) if a == "--env"] == \
            ["SAFETY_FILTER=1", "SAFETY_RESTRICTED_MOVIES=/profiles/r.json"]
        # Also next to an ended experiment that is itself NOT carried.
        _, rec, carry = decide(inspect_json(E1_ENV + ["SAFETY_FILTER=1"]), "2026-11-16T11:30:00Z")
        assert [carry[i + 1] for i, a in enumerate(carry) if a == "--env"] == ["SAFETY_FILTER=1"]
        assert not rec["experiment_env_carried"]

    def test_diversify_standing_setting_is_always_carried(self):
        """M4 fairness: the adopted E3 spreading survives retrains like the age filter."""
        env = ["EXPERIMENT_NAME=", "DIVERSIFY=1", "DIVERSIFY_KEEP=3", "SAFETY_FILTER=1"]
        code, rec, carry = decide(inspect_json(env), "2026-12-04T11:30:00Z")
        assert code == 0
        assert [carry[i + 1] for i, a in enumerate(carry) if a == "--env"] == \
            ["DIVERSIFY=1", "DIVERSIFY_KEEP=3", "SAFETY_FILTER=1"]
        _, rec, carry = decide(inspect_json(E1_ENV + ["DIVERSIFY=1"]), "2026-11-16T11:30:00Z")
        assert [carry[i + 1] for i, a in enumerate(carry) if a == "--env"] == ["DIVERSIFY=1"]

    def test_carry_over_has_experiment_env_request_log_and_profiles(self):
        _, _, carry = decide(inspect_json(), "2026-11-16T03:00:00Z", allow=True)
        pairs = [carry[i + 1] for i, a in enumerate(carry) if a == "--env"]
        assert pairs == sorted(E1_ENV)
        assert carry[carry.index("--request-log-dir") + 1] == "/shared/request-log"
        assert carry[carry.index("--profiles-dir") + 1] == "/data/profiles"

    def test_carry_over_falls_back_to_mounts_and_explicit_dirs_win(self):
        info = inspect_json(labels={}, mounts=[{"Destination": "/request-log", "Source": "/m/log"},
                                              {"Destination": "/profiles", "Source": "/m/prof"}])
        _, _, carry = decide(info, "2026-11-16T11:30:00Z")   # no experiment in this info
        assert "/m/log" in carry and "/m/prof" in carry
        _, _, carry = decide(info, "2026-11-16T11:30:00Z", request_log_dir="/x")
        assert "/x" in carry and "/m/log" not in carry


@pytest.fixture
def fake_docker(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    d = bindir / "docker"
    d.write_text('#!/bin/bash\nif [[ "$1" == inspect ]]; then\n'
                 '  if [[ -f "$FAKE_INSPECT" ]]; then cat "$FAKE_INSPECT"; exit 0; fi\n'
                 '  echo "Error: No such object: $2" >&2; exit 1\nfi\nexit 0\n')
    d.chmod(0o755)
    return bindir


def test_guard_cli_with_fake_docker(tmp_path, fake_docker):
    insp = tmp_path / "inspect.json"
    insp.write_text(json.dumps([inspect_json()]))
    env = {**os.environ, "PATH": f"{fake_docker}:{os.environ['PATH']}", "FAKE_INSPECT": str(insp)}
    base = [sys.executable, os.path.join(REPO, "scripts", "retrain_guard.py"), "experiment",
            "--container", "team24-rec-8082", "--out", str(tmp_path / "g.json"),
            "--args-out", str(tmp_path / "a.txt")]
    r = subprocess.run(base + ["--now", "2026-11-16T03:00:00Z"], capture_output=True, text=True, env=env)
    assert r.returncode == 7 and r.stdout.startswith("REFUSED|")
    r = subprocess.run(base + ["--now", "2026-11-16T11:30:00Z"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and r.stdout.startswith("CLEAR|")
    lines = (tmp_path / "a.txt").read_text().splitlines()
    assert "EXPERIMENT_NAME=e1_cold_start" not in lines and "--request-log-dir" in lines   # ended: dropped


class TestFreshness:
    def write(self, tmp_path, stamp):
        (tmp_path / "ratings.csv").write_text(
            f"timestamp,user_id,movie_id,rating\n2026-11-15T01:00:00,1,a,5\n{stamp},2,b,6\n")
        (tmp_path / "watches.csv").write_text(
            "timestamp,user_id,movie_id,minute_segment\n2026-11-14T23:00:00.5,1,a,3\n")

    def test_fresh_and_stale(self, tmp_path):
        self.write(tmp_path, "2026-11-15T20:00:00")
        now = datetime(2026, 11, 16, 6, 0, tzinfo=timezone.utc)
        assert guard.check_freshness(str(tmp_path), 24, now)[0]
        assert not guard.check_freshness(str(tmp_path), 9, now)[0]
        assert guard.check_freshness(str(tmp_path), 0, now)[0]    # disabled

    def test_missing_files_fail(self, tmp_path):
        assert not guard.check_freshness(str(tmp_path), 24)[0]

    def test_cli_exit_code(self, tmp_path):
        self.write(tmp_path, "2026-11-01T00:00:00")
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "retrain_guard.py"), "freshness",
                            "--raw", str(tmp_path), "--max-age-hours", "24",
                            "--now", "2026-11-20T00:00:00Z"], capture_output=True, text=True)
        assert r.returncode == 6 and "stale" in r.stdout


# ------------------------------------------------------------ script, end to end with shims

@pytest.fixture
def senv(tmp_path, fake_docker):
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    fake = tmp_path / "fakepython"
    fake.write_text(FAKE_PYTHON % {"python": sys.executable})
    fake.chmod(0o755)
    health = FakeHealth("some-live-model")
    insp = tmp_path / "inspect.json"
    e = dict(os.environ, TEAM24_DATA_DIR=str(data), PYTHON=str(fake), FAKE_LOG=str(tmp_path / "calls.log"),
             FAKE_NDCG="0.40", PATH=f"{fake_docker}:{os.environ['PATH']}", FAKE_INSPECT=str(insp))
    for k in ("TEAM24_API_URL", "TEAM24_PROFILES_DIR", "TEAM24_REQUEST_LOG_DIR"):
        e.pop(k, None)
    yield type("E", (), dict(data=data, env=e, health=health, calls=tmp_path / "calls.log", inspect=insp))
    health.close()


def run(senv, *args, dry=True, age0=True):
    cmd = ["bash", SCRIPT, "--skip-ingest", "--port", str(senv.health.port), "--first-deploy"]
    if dry:
        cmd.append("--dry-run")
    if age0:
        cmd += ["--max-data-age-hours", "0"]
    return subprocess.run(cmd + list(args), capture_output=True, text=True, env=senv.env, timeout=90)


def calls(senv):
    return senv.calls.read_text().splitlines() if senv.calls.exists() else []


def summary(senv):
    (d,) = sorted((senv.data / "updates").iterdir())
    return json.load(open(d / "summary.json")), d


def test_stale_data_aborts_before_training(senv):
    (senv.data / "raw" / "ratings.csv").write_text("timestamp,user_id,movie_id,rating\n2026-10-01T00:00:00,1,a,5\n")
    r = run(senv, age0=False)
    assert r.returncode == 6 and "stale data" in r.stdout
    assert not any(c.startswith(("split", "run", "tune")) for c in calls(senv))
    assert summary(senv)[0]["status"] == "stale_data"


def test_tune_runs_on_the_split_before_train_and_train_reuses_it(senv):
    r = run(senv)
    assert r.returncode == 0, r.stdout
    c = calls(senv)
    steps = [x.split()[0] for x in c if x.split()[0] in ("split", "tune", "run")]
    assert steps == ["split", "tune", "run"]
    assert "--reuse-split" in [x for x in c if x.startswith("run")][0]
    assert "--pop-weight" not in [x for x in c if x.startswith("run")][0]


def test_pop_weight_override_and_no_tune(senv):
    run(senv, "--pop-weight", "0.6")
    c = calls(senv)
    assert not any(x.startswith("tune") for x in c)
    assert "--pop-weight 0.6" in [x for x in c if x.startswith("run")][0]
    shutil.rmtree(senv.data / "models"); senv.calls.unlink()
    run(senv, "--no-tune")
    assert not any(x.startswith("tune") for x in calls(senv))
    assert run(senv, "--pop-weight", "abc").returncode == 2


def test_refuses_to_deploy_during_the_experiment_but_builds_the_bundle(senv):
    senv.inspect.write_text(json.dumps([inspect_json()]))
    r = run(senv, "--experiment-ends-at", "2999-01-01T00:00:00Z", dry=False)
    assert r.returncode == 7, r.stdout + r.stderr
    assert "experiment guard: REFUSED" in r.stdout and "NOT deploying" in r.stdout
    assert any(c.startswith("promote") for c in calls(senv))        # bundle is ready
    s, d = summary(senv)
    assert s["status"] == "refused_experiment" and s["deployed"] == "0"
    assert json.load(open(d / "guard.json"))["verdict"] == "REFUSED"
    assert (d / "retrain.log").exists() and (d / "health_before.json").exists()


def deploy_line(r):
    return [l for l in r.stdout.splitlines() if "to deploy it:" in l][0]


def test_ended_experiment_is_not_carried_into_the_deploy_command(senv):
    senv.inspect.write_text(json.dumps([inspect_json()]))
    r = run(senv, "--experiment-ends-at", "2020-01-01T00:00:00Z")
    assert r.returncode == 0, r.stdout
    deploy = deploy_line(r)
    assert "EXPERIMENT_" not in deploy
    assert "--request-log-dir /shared/request-log" in deploy and "--profiles-dir /data/profiles" in deploy
    assert "not carried over" in r.stdout


def test_keep_ended_experiment_carries_it(senv):
    senv.inspect.write_text(json.dumps([inspect_json()]))
    r = run(senv, "--experiment-ends-at", "2020-01-01T00:00:00Z", "--keep-ended-experiment")
    deploy = deploy_line(r)
    for e in E1_ENV:
        assert f"--env {e}" in deploy


def test_allow_during_a_running_experiment_carries_env_into_the_deploy_command(senv):
    senv.inspect.write_text(json.dumps([inspect_json()]))
    r = run(senv, "--allow-during-experiment", "--experiment-ends-at", "2999-01-01T00:00:00Z")
    deploy = deploy_line(r)
    for e in E1_ENV:
        assert f"--env {e}" in deploy
    assert "--request-log-dir /shared/request-log" in deploy


def test_allow_flag_lets_the_guard_pass_in_a_dry_run(senv):
    senv.inspect.write_text(json.dumps([inspect_json()]))
    r = run(senv, "--allow-during-experiment", "--experiment-ends-at", "2999-01-01T00:00:00Z")
    assert r.returncode == 0 and "experiment guard: ALLOWED" in r.stdout


def test_evidence_folder_on_a_normal_run(senv):
    r = run(senv)
    assert r.returncode == 0
    s, d = summary(senv)
    assert s["status"] == "completed" and s["gate"] == "PASS" and s["new_ndcg20"] == "0.4"
    assert json.load(open(d / "gate.json"))["verdict"] == "PASS"
    assert (senv.data / "logs").is_dir() and any((senv.data / "logs").glob("retrain_*.log"))


def test_busy_profile_refresh_skips_the_run(senv, tmp_path):
    flock = shutil.which("flock")
    if not flock:
        pytest.skip("flock not available")
    prof = tmp_path / "prof"; prof.mkdir()
    lock = prof / ".refresh.lock"; lock.write_text("")
    holder = subprocess.Popen([flock, str(lock), "sleep", "20"])
    try:
        r = run(senv, "--profiles-dir", str(prof), "--profile-lock-wait", "1")
        assert r.returncode == 9 and "profile refresh" in r.stdout
        assert not calls(senv)
    finally:
        holder.kill()


def test_help_documents_the_new_options():
    out = subprocess.run(["bash", SCRIPT, "--help"], capture_output=True, text=True).stdout
    for flag in ("--pop-weight", "--no-tune", "--max-data-age-hours", "--allow-during-experiment",
                 "--experiment-ends-at", "--profiles-dir", "--request-log-dir", "--profile-lock-wait",
                 "--ingest-only", "--no-compact-watches"):
        assert flag in out, flag


def run_ingest(senv, *args, extra_env=None):
    cmd = ["bash", SCRIPT, "--port", str(senv.health.port), "--first-deploy", "--dry-run",
           "--max-data-age-hours", "0", *args]
    # Any open port stands in for the broker (the ingest itself is faked).
    env = {**senv.env, "KAFKA_BOOTSTRAP": f"127.0.0.1:{senv.health.port}", **(extra_env or {})}
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=90)


def test_unreachable_kafka_without_a_tunnel_key_exits_10_before_ingest(senv, tmp_path):
    r = run_ingest(senv, extra_env={"KAFKA_BOOTSTRAP": "127.0.0.1:1",
                                    "KAFKA_TUNNEL_KEY": str(tmp_path / "no-such-key")})
    assert r.returncode == 10, r.stdout + r.stderr
    assert "Kafka not reachable" in r.stdout + r.stderr
    assert not any(x.startswith("ingest") for x in calls(senv))


def test_ingest_stages_new_messages_then_merges_into_the_window(senv):
    r = run_ingest(senv, "--num-messages", "123", "--window-days", "3", "--max-watch-events", "999")
    assert r.returncode == 0, r.stdout + r.stderr
    c = calls(senv)
    steps = [x.split()[0] for x in c]
    assert steps.index("ingest") < steps.index("merge-raw") < steps.index("fetch") < steps.index("split")
    ingest = [x for x in c if x.startswith("ingest")][0]
    assert "--num-messages 123" in ingest and "raw.new" in ingest
    assert f"--resume-from {senv.data}/raw/ingest_offsets.json" in ingest
    merge = [x for x in c if x.startswith("merge-raw")][0]
    assert "--window-days 3" in merge and "--max-watch-events 999" in merge and "raw.new" in merge


def test_a_failed_ingest_never_reaches_the_merge(senv):
    r = run_ingest(senv, extra_env={"FAKE_INGEST_FAIL": "1"})
    assert r.returncode != 0
    assert not any(x.startswith(("merge-raw", "split", "run")) for x in calls(senv))


# One script run per test: two runs in the same second share a version stamp (and its model dir).
def test_the_merge_compacts_watches_by_default(senv):
    r = run_ingest(senv)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--compact-watches" in [x for x in calls(senv) if x.startswith("merge-raw")][0]


def test_compaction_can_be_turned_off(senv):
    r = run_ingest(senv, "--no-compact-watches")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--compact-watches" not in [x for x in calls(senv) if x.startswith("merge-raw")][0]


def test_ingest_only_merges_new_data_and_stops_before_fetch_train_and_deploy(senv):
    r = run_ingest(senv, "--ingest-only")
    assert r.returncode == 0, r.stdout + r.stderr
    steps = [x.split()[0] for x in calls(senv)]
    assert steps == ["ingest", "merge-raw"], steps
    (d,) = sorted((senv.data / "updates" / "ingest").iterdir())
    assert json.load(open(d / "summary.json"))["status"] == "ingested"
    assert not [p for p in (senv.data / "updates").iterdir() if p.name != "ingest"]
    assert "ingest-only run done" in r.stdout
