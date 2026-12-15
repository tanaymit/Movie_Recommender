"""
Tests for the offline gate in scripts/retrain_and_deploy.sh (W8).

The gate decides whether a freshly trained model is allowed to replace the one
currently serving. Getting it wrong in either direction is costly: too strict
and models never update, too lax and a bad retrain silently degrades
production. The comparison itself is a small inline Python snippet in the
shell script, so these tests exercise the script end to end with `--dry-run`
against a fake data directory rather than re-implementing the arithmetic.
"""

import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "retrain_and_deploy.sh")


sys.path.insert(0, os.path.join(REPO, "scripts"))
import retrain_gate  # noqa: E402


def gate_decision(live_ndcg, new_ndcg, limit, floor=0.0):
    """The decision function the script calls (scripts/retrain_gate.py gate)."""
    verdict, delta, _ = retrain_gate.decide(live_ndcg, new_ndcg, limit, floor)
    return verdict, float(delta) if delta not in ("nan", "n/a") else float("nan")


class TestGateArithmetic:
    def test_improvement_passes(self):
        verdict, delta = gate_decision(0.40, 0.46, 0.02)
        assert verdict == "PASS"
        assert delta == pytest.approx(-0.06)

    def test_identical_accuracy_passes(self):
        assert gate_decision(0.4626, 0.4626, 0.02)[0] == "PASS"

    def test_small_regression_within_the_margin_passes(self):
        """Run-to-run noise must not block every update."""
        assert gate_decision(0.4626, 0.4500, 0.02)[0] == "PASS"

    def test_regression_exactly_at_the_limit_passes(self):
        """The threshold is 'more than', so the boundary is allowed."""
        assert gate_decision(0.4600, 0.4400, 0.02)[0] == "PASS"

    def test_regression_beyond_the_limit_fails(self):
        verdict, delta = gate_decision(0.4626, 0.4000, 0.02)
        assert verdict == "FAIL"
        assert delta == pytest.approx(0.0626)

    def test_collapse_to_zero_fails(self):
        """A model that fails to load and scores 0 must never be deployed."""
        assert gate_decision(0.4626, 0.0, 0.02)[0] == "FAIL"

    def test_a_stricter_limit_blocks_what_a_looser_one_allows(self):
        assert gate_decision(0.46, 0.45, 0.02)[0] == "PASS"
        assert gate_decision(0.46, 0.45, 0.005)[0] == "FAIL"

    @pytest.mark.parametrize("live,new", [
        (0.46, float("nan")), (float("nan"), 0.46), ("nan", "nan"), (0.46, float("inf")),
        (float("inf"), 0.46), (0.46, ""), ("", 0.46), (0.46, None), (0.46, "abc")])
    def test_non_finite_or_unparsable_values_fail(self, live, new):
        """`drop > limit` is False for NaN, so PASS must be positively established."""
        assert gate_decision(live, new, 0.02)[0] == "FAIL"

    def test_floor_blocks_a_model_that_is_merely_close_to_a_bad_baseline(self):
        """A ratchet: 0.20 vs a live 0.21 is within the drop limit but under the floor."""
        assert gate_decision(0.21, 0.20, 0.02, floor=0.0)[0] == "PASS"
        assert gate_decision(0.21, 0.20, 0.02, floor=0.30)[0] == "FAIL"

    def test_floor_boundary_passes(self):
        assert gate_decision(0.31, 0.30, 0.02, floor=0.30)[0] == "PASS"

    def test_no_baseline_still_enforces_the_floor(self):
        """--first-deploy allows a missing baseline, not a broken model."""
        assert retrain_gate.decide(None, 0.40, 0.02, 0.30)[0] == "PASS"
        assert retrain_gate.decide(None, 0.10, 0.02, 0.30)[0] == "FAIL"
        assert retrain_gate.decide(None, float("nan"), 0.02, 0.30)[0] == "FAIL"

    def test_cli_exit_codes(self):
        base = [sys.executable, os.path.join(REPO, "scripts", "retrain_gate.py"), "gate",
                "--max-drop", "0.02", "--min-ndcg", "0.30"]
        ok = subprocess.run(base + ["--new", "0.46", "--live", "0.4626"], capture_output=True, text=True)
        bad = subprocess.run(base + ["--new", "nan", "--live", "0.4626"], capture_output=True, text=True)
        assert ok.returncode == 0 and ok.stdout.startswith("PASS|")
        assert bad.returncode == 3 and bad.stdout.startswith("FAIL|")


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
class TestScriptContract:
    def test_help_exits_zero_and_documents_the_gate(self):
        out = subprocess.run(["bash", SCRIPT, "--help"], capture_output=True, text=True)
        assert out.returncode == 0
        assert "--max-ndcg-drop" in out.stdout
        assert "--dry-run" in out.stdout
        for flag in ("--first-deploy", "--baseline-ndcg", "--min-ndcg", "--keep", "--bind",
                     "--app-ports", "--name", "--fail-on-drift", "--max-error-rate"):
            assert flag in out.stdout, flag

    def test_unknown_option_is_rejected(self):
        out = subprocess.run(["bash", SCRIPT, "--nope"], capture_output=True, text=True)
        assert out.returncode == 2
        assert "unknown option" in out.stderr

    def test_script_is_syntactically_valid(self):
        assert subprocess.run(["bash", "-n", SCRIPT]).returncode == 0

    def test_script_is_executable(self):
        assert os.access(SCRIPT, os.X_OK), "retrain_and_deploy.sh must be executable"


class TestLiveVersionLookup:
    """The gate reads the live model's NDCG out of its bundle metadata."""

    def test_reads_ndcg_from_a_promoted_bundle(self, tmp_path):
        md = tmp_path / "metadata.json"
        md.write_text(json.dumps({"version": "v1", "evaluation": {"accuracy": {"ndcg@20": 0.4626}}}))
        assert retrain_gate.read_ndcg(str(md)) == 0.4626

    def test_reads_ndcg_from_an_evaluation_json(self, tmp_path):
        ev = tmp_path / "evaluation.json"
        ev.write_text(json.dumps({"accuracy": {"ndcg@20": 0.39}}))
        assert retrain_gate.read_ndcg(str(ev)) == 0.39

    def test_bundle_without_an_evaluation_yields_empty(self, tmp_path):
        """No number found: the script then fails closed unless told otherwise."""
        md = tmp_path / "metadata.json"
        md.write_text(json.dumps({"version": "v1"}))
        assert retrain_gate.read_ndcg(str(md)) == ""

    def test_bundle_with_a_null_evaluation_yields_empty(self, tmp_path):
        md = tmp_path / "metadata.json"
        md.write_text(json.dumps({"version": "v1", "evaluation": None}))
        assert retrain_gate.read_ndcg(str(md)) == ""

    def test_nan_in_a_sidecar_is_read_not_skipped(self, tmp_path):
        """Python's json accepts NaN; it must reach the gate and FAIL there."""
        md = tmp_path / "m.json"
        md.write_text('{"evaluation": {"accuracy": {"ndcg@20": NaN}}}')
        assert retrain_gate.decide(retrain_gate.read_ndcg(str(md)), 0.46, 0.02, 0.3)[0] == "FAIL"


class TestVersionDirectoryHandling:
    """
    train.latest_version() returns the version DIRECTORY, not a bare version
    id. An earlier version of the script treated it as an id and built
    "<models>/b/<models>/b/<version>/evaluation.json", which aborted every run
    right after a successful train. This pins the contract.
    """

    def test_latest_version_returns_a_path_not_an_id(self, tmp_path):
        import json as _json
        from pipeline import train

        models_root = tmp_path / "models"
        version = "20261025T215410Z"
        vdir = models_root / "b" / version
        vdir.mkdir(parents=True)
        (vdir / "metadata.json").write_text(_json.dumps({"version": version}))

        got = train.latest_version("b", models_root=str(models_root))
        assert got is not None
        assert os.path.basename(got) == version, "basename() is how the script derives the id"
        assert os.path.isdir(got), "the return value is a directory path"

    def test_evaluation_json_sits_inside_that_directory(self, tmp_path):
        import json as _json
        from pipeline import train

        models_root = tmp_path / "models"
        vdir = models_root / "b" / "20261025T215410Z"
        vdir.mkdir(parents=True)
        (vdir / "metadata.json").write_text(_json.dumps({"version": "20261025T215410Z"}))
        (vdir / "evaluation.json").write_text(_json.dumps({"accuracy": {"ndcg@20": 0.4626}}))

        version_dir = train.latest_version("b", models_root=str(models_root))
        assert os.path.isfile(os.path.join(version_dir, "evaluation.json"))


class TestSidecarBaseline:
    """
    A bundle promoted by the pipeline carries metadata.json. The first
    production bundle was assembled by hand and has no metadata.json, so the
    gate falls back to <models>/evaluations/<version>.json and then to the
    baseline committed in the repo.
    """

    def test_committed_baseline_for_the_m1_production_model(self):
        path = os.path.join(REPO, "evaluation", "results", "m2", "baselines", "m1-prod-e204089.json")
        value = retrain_gate.read_ndcg(path)
        comparison = json.load(open(os.path.join(REPO, "evaluation", "results", "comparison.json")))
        model_b = comparison["results"]["Content-Based (TF-IDF)"]["accuracy"]["ndcg@20"]
        assert value == pytest.approx(model_b)
        assert "provenance" in json.load(open(path))

    def test_script_checks_all_locations(self):
        text = open(SCRIPT).read()
        assert "$SERVING_ROOT/$LIVE_VERSION/metadata.json" in text
        assert "$DATA_DIR/models/evaluations/$LIVE_VERSION.json" in text
        assert "evaluation/results/m2/baselines/$LIVE_VERSION.json" in text


# ---------------------------------------------------------------------------
# End-to-end script behaviour with a fake `pipeline` and a fake /health
# ---------------------------------------------------------------------------

FAKE_PYTHON = r"""#!%(python)s
import json, os, sys
args = sys.argv[1:]
if args[:2] == ["-m", "pipeline"]:
    data = os.environ["TEAM24_DATA_DIR"]
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(" ".join(args[2:]) + "\n")
    def opt(name):
        return args[args.index(name) + 1] if name in args else None
    step = args[2]
    if step == "ingest" and os.environ.get("FAKE_INGEST_FAIL"):
        sys.exit(2)
    if step == "quality" and os.environ.get("FAKE_QUALITY_FAIL"):
        sys.exit(2)
    if step == "quality":
        open(opt("--output"), "w").write("{}")
    if step == "youth-audit" and os.environ.get("FAKE_AUDIT_FAIL"):
        sys.exit(1)
    if step == "split":
        os.makedirs(os.path.join(data, "processed"), exist_ok=True)
        yf = {"enabled": os.environ.get("FAKE_YOUTH_ENABLED", "1") == "1",
              "excluded_minors": 3, "excluded_unknown_age": 1, "excluded_users_sha256": "ab" * 32}
        json.dump({"youth_filter": yf}, open(os.path.join(data, "processed", "split_meta.json"), "w"))
    if step == "run":
        d = os.path.join(data, "models", "b", opt("--version"))
        os.makedirs(d)
        json.dump({"version": opt("--version")}, open(os.path.join(d, "metadata.json"), "w"))
        json.dump({"accuracy": {"ndcg@20": float(os.environ["FAKE_NDCG"])}},
                  open(os.path.join(d, "evaluation.json"), "w"))
        # a decoy: a newer, very different version that "latest" would pick
        decoy = os.path.join(data, "models", "b", "99999999T999999Z")
        os.makedirs(decoy, exist_ok=True)
        json.dump({"version": "99999999T999999Z", "created_at": "2999"}, open(os.path.join(decoy, "metadata.json"), "w"))
        json.dump({"accuracy": {"ndcg@20": 0.01}}, open(os.path.join(decoy, "evaluation.json"), "w"))
    if step == "promote":
        d = os.path.join(data, "models", "serving", opt("--bundle-version"))
        os.makedirs(d)
        open(os.path.join(d, "VERSION"), "w").write(opt("--bundle-version") + "\n")
    sys.exit(0)
os.execv(%(python)r, [%(python)r] + args)
"""


class FakeHealth:
    def __init__(self, version):
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if outer.version is None:
                    self.send_response(503); self.end_headers(); return
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"model_version": outer.version}).encode())

            def log_message(self, *a):
                pass

        self.version = version
        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    fake = tmp_path / "fakepython"
    fake.write_text(FAKE_PYTHON % {"python": sys.executable})
    fake.chmod(0o755)
    health = FakeHealth("some-live-model")
    e = dict(os.environ, TEAM24_DATA_DIR=str(data), PYTHON=str(fake),
             FAKE_LOG=str(tmp_path / "calls.log"), FAKE_NDCG="0.40")
    e.pop("TEAM24_API_URL", None)
    yield types.SimpleNamespace(data=data, env=e, health=health, calls=tmp_path / "calls.log")
    health.close()


def run_script(env, *args, extra_env=None, timeout=60):
    e = dict(env.env, **(extra_env or {}))
    return subprocess.run(["bash", SCRIPT, "--skip-ingest", "--dry-run", "--port", str(env.health.port),
                           "--max-data-age-hours", "0", *args], capture_output=True, text=True, env=e, timeout=timeout)


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("curl") is None,
                    reason="bash/curl not available")
class TestScriptGate:
    def test_fails_closed_without_a_baseline(self, env):
        r = run_script(env)
        assert r.returncode == 4, r.stdout + r.stderr
        assert "no baseline" in r.stdout and "--first-deploy" in r.stdout
        assert not env.calls.exists() or "run" not in env.calls.read_text()  # before any training

    def test_fails_closed_when_health_is_down(self, env):
        env.health.version = None
        r = run_script(env)
        assert r.returncode == 4
        assert "did not answer" in r.stdout

    def test_first_deploy_override_passes_above_the_floor(self, env):
        r = run_script(env, "--first-deploy")
        assert r.returncode == 0, r.stdout
        assert "offline gate: PASS" in r.stdout and "first deploy" in r.stdout

    def test_first_deploy_still_enforces_the_floor(self, env):
        r = run_script(env, "--first-deploy", extra_env={"FAKE_NDCG": "0.10"})
        assert r.returncode == 3
        assert "below the absolute floor" in r.stdout

    def test_no_gate_override_skips_the_gate(self, env):
        r = run_script(env, "--no-gate", extra_env={"FAKE_NDCG": "0.10"})
        assert r.returncode == 0
        assert "SKIPPED (--no-gate)" in r.stdout

    def test_baseline_flag_passes_within_the_limit(self, env):
        r = run_script(env, "--baseline-ndcg", "0.41")
        assert r.returncode == 0 and "offline gate: PASS" in r.stdout

    def test_baseline_flag_fails_beyond_the_limit(self, env):
        r = run_script(env, "--baseline-ndcg", "0.50")
        assert r.returncode == 3 and "offline gate: FAIL" in r.stdout

    def test_drop_exactly_at_the_limit_passes(self, env):
        r = run_script(env, "--baseline-ndcg", "0.42", "--max-ndcg-drop", "0.02")
        assert r.returncode == 0

    def test_nan_baseline_fails(self, env):
        r = run_script(env, "--baseline-ndcg", "nan")
        assert r.returncode == 3 and "not a finite number" in r.stdout

    def test_nan_new_ndcg_fails(self, env):
        r = run_script(env, "--baseline-ndcg", "0.40", extra_env={"FAKE_NDCG": "nan"})
        assert r.returncode == 3 and "not a finite number" in r.stdout

    def test_floor_applies_even_with_a_matching_baseline(self, env):
        r = run_script(env, "--baseline-ndcg", "0.25", extra_env={"FAKE_NDCG": "0.24"})
        assert r.returncode == 3 and "floor" in r.stdout

    def test_committed_baseline_is_found_by_live_version(self, env):
        env.health.version = "m1-prod-e204089"
        r = run_script(env, extra_env={"FAKE_NDCG": "0.30"})
        assert "evaluation/results/m2/baselines/m1-prod-e204089.json" in r.stdout
        assert r.returncode == 3  # 0.30 is far below the recorded 0.4626

    def test_data_dir_sidecar_is_found(self, env):
        (env.data / "models" / "evaluations").mkdir(parents=True)
        (env.data / "models" / "evaluations" / "some-live-model.json").write_text(
            json.dumps({"evaluation": {"accuracy": {"ndcg@20": 0.41}}}))
        r = run_script(env)
        assert r.returncode == 0 and "evaluations/some-live-model.json" in r.stdout

    def test_data_quality_failure_aborts_before_training(self, env):
        (env.data / "raw" / "movies.jsonl").write_text("{}\n")
        r = run_script(env, "--first-deploy", extra_env={"FAKE_QUALITY_FAIL": "1"})
        assert r.returncode == 5 and "data quality check failed" in r.stdout
        assert "run " not in env.calls.read_text()

    def test_quality_gets_a_real_threshold_and_drift_is_opt_in(self, env):
        (env.data / "raw" / "movies.jsonl").write_text("{}\n")
        run_script(env, "--first-deploy")
        line = [x for x in env.calls.read_text().splitlines() if x.startswith("quality")][0]
        assert "--max-error-rate 0.05" in line and "--fail-on-drift" not in line
        shutil.rmtree(env.data / "models")
        run_script(env, "--first-deploy", "--fail-on-drift")
        assert any("--fail-on-drift" in x for x in env.calls.read_text().splitlines() if x.startswith("quality"))


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("curl") is None,
                    reason="bash/curl not available")
class TestScriptPipelineWiring:
    def test_version_is_pinned_and_a_newer_decoy_is_ignored(self, env):
        r = run_script(env, "--first-deploy")
        assert r.returncode == 0, r.stdout
        calls = env.calls.read_text().splitlines()
        run_line = [c for c in calls if c.startswith("run ")][0]
        version = run_line.split("--version ")[1].split()[0]
        assert "--no-promote" in run_line
        assert f"cold-start --version {version}" in calls
        promote = [c for c in calls if c.startswith("promote")][0]
        assert f"--version {version}" in promote and f"--bundle-version {version}" in promote
        assert "--no-current" in promote, "current must not move before the deploy succeeds"
        # the decoy (NDCG 0.01, "latest") would have failed the floor
        assert f"new version: {version}" in r.stdout

    def test_dry_run_prints_the_deploy_command_with_pass_through_flags(self, env):
        r = run_script(env, "--first-deploy", "--bind", "127.0.0.1", "--app-ports", "18096 18097",
                       "--name", "team24-test")
        assert "--bind 127.0.0.1" in r.stdout
        assert "--app-ports 18096 18097" in r.stdout and "--name team24-test" in r.stdout
        text = open(SCRIPT).read()
        assert "--bind 0.0.0.0" not in text.split("set -euo pipefail")[1].replace("BIND=0.0.0.0", "")
        assert "--no-current" in text

    def test_data_dir_does_not_depend_on_a_specific_user(self):
        assert "tanaymit" not in open(SCRIPT).read()


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("curl") is None,
                    reason="bash/curl not available")
class TestLock:
    def test_overlapping_run_fails_fast(self, env):
        import fcntl
        lock = env.data / ".retrain.lock"
        with open(lock, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            r = run_script(env, "--first-deploy")
        assert r.returncode == 1
        assert "another retrain is running" in r.stderr
        assert not env.calls.exists(), "nothing may run while another retrain holds the lock"

    def test_lock_is_released_after_a_run(self, env):
        assert run_script(env, "--first-deploy").returncode == 0
        shutil.rmtree(env.data / "models")
        assert run_script(env, "--first-deploy").returncode == 0

    def test_mkdir_fallback_when_flock_is_missing(self, env, tmp_path):
        """Without flock the script uses an atomic mkdir lock (macOS)."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for tool in ("bash", "curl", "date", "tee", "cat", "sed", "awk", "md5sum", "cut", "sleep",
                     "mkdir", "rm", "dirname", "kill", "env", "cp", "uname", "ls"):
            path = shutil.which(tool)
            if path:
                (bin_dir / tool).symlink_to(path)
        e = {"PATH": str(bin_dir)}
        held = env.data / ".retrain.lock.d"
        held.mkdir()
        (held / "pid").write_text(str(os.getpid()))   # a live owner
        r = run_script(env, "--first-deploy", extra_env=dict(e, PATH=str(bin_dir)))
        assert r.returncode == 1 and "another retrain is running" in r.stderr
        held.joinpath("pid").write_text("999999999")  # dead owner: stale, cleared
        r = run_script(env, "--first-deploy", extra_env=dict(e, PATH=str(bin_dir)))
        assert r.returncode == 0, r.stdout + r.stderr
        assert not held.exists(), "mkdir lock must be removed on exit"


class TestPruning:
    def make(self, root, names):
        root.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names):
            d = root / name
            d.mkdir()
            os.utime(d, (1000 + i, 1000 + i))

    def test_keeps_the_newest_n(self, tmp_path):
        root = tmp_path / "b"
        self.make(root, [f"v{i}" for i in range(8)])
        removed = retrain_gate.prune(3, [], [str(root)])
        assert sorted(os.path.basename(p) for p in removed) == [f"v{i}" for i in range(5)]
        assert sorted(os.listdir(root)) == ["v5", "v6", "v7"]

    def test_never_deletes_the_live_bundle_or_current_target(self, tmp_path):
        root = tmp_path / "serving"
        self.make(root, [f"v{i}" for i in range(6)])
        os.symlink("v0", root / "current")
        live = root / "v1"
        removed = retrain_gate.prune(1, [str(live)], [str(root)])
        left = set(os.listdir(root))
        assert {"v0", "v1", "v5", "current"} <= left, left
        assert not {os.path.basename(p) for p in removed} & {"v0", "v1", "v5"}
        assert os.path.islink(root / "current") and (root / "current").resolve().exists()

    def test_protects_by_version_name_across_roots(self, tmp_path):
        """The live version name protects the matching model/cold-start dirs too."""
        b, cold = tmp_path / "b", tmp_path / "cold_start"
        self.make(b, ["old", "mid", "new"])
        self.make(cold, ["old", "mid", "new"])
        retrain_gate.prune(1, ["old"], [str(b), str(cold)])
        assert sorted(os.listdir(b)) == ["new", "old"] and sorted(os.listdir(cold)) == ["new", "old"]

    def test_keep_zero_still_spares_protected(self, tmp_path):
        root = tmp_path / "b"
        self.make(root, ["a", "b"])
        retrain_gate.prune(0, ["a"], [str(root)])
        assert os.listdir(root) == ["a"]

    def test_dry_run_deletes_nothing(self, tmp_path):
        root = tmp_path / "b"
        self.make(root, ["a", "b", "c"])
        assert len(retrain_gate.prune(1, [], [str(root)], dry_run=True)) == 2
        assert len(os.listdir(root)) == 3


class TestBundleReadability:
    def test_flags_files_the_container_user_cannot_read(self, tmp_path):
        d = tmp_path / "bundle"
        d.mkdir()
        os.chmod(d, 0o755)
        f = d / "model_b_content.pkl"
        f.write_bytes(b"x")
        os.chmod(f, 0o600)
        problems, _ = retrain_gate.check_readable(str(d))
        assert any("not world-readable" in p for p in problems)
        os.chmod(f, 0o644)
        assert retrain_gate.check_readable(str(d))[0] == []
