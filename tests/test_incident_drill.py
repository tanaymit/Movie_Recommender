"""
scripts/incident_drill.sh (M3 task 11) without touching production: a fake
`docker` on PATH and a fake Prometheus/Alertmanager served from a thread.

The properties worth testing are the safety ones. The drill deliberately
breaks a service that is being graded continuously, so what must hold is:
the watchdog pause file never survives the run (whatever happens, including
a crash or a SIGINT), only the app container is ever stopped, and the script
refuses to start at all when production is already unhealthy.
"""

import json
import os
import signal
import stat
import subprocess
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRILL = os.path.join(REPO, "scripts", "incident_drill.sh")


# --------------------------------------------------------------- fixtures ---

def _executable(path, text):
    path.write_text(textwrap.dedent(text).lstrip())
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class _Fake:
    """Stands in for Prometheus, Alertmanager and the service endpoints."""

    def __init__(self):
        self.up = "1"
        self.health = {"status": "ok", "model_version": "20261117T144351Z"}
        self.edge_code = 200
        self.alerts = [{"labels": {"alertname": "Watchdog"},
                        "status": {"state": "active"}}]
        self.rule_state = "inactive"
        # Flip to firing after this many /api/v2/alerts polls.
        self.fire_after = None
        self._alert_polls = 0
        # Alertmanager's alertmanager_notifications_total; None = /metrics 404.
        self.notifications = None
        # Count a sent notification once AppDown has fired (the 30 s group_wait).
        self.deliver = True

    def fire(self):
        self.alerts = [{"labels": {"alertname": "AppDown"},
                        "status": {"state": "active"}}]
        self.rule_state = "firing"

    def resolve(self):
        self.alerts = [{"labels": {"alertname": "Watchdog"},
                        "status": {"state": "active"}}]
        self.rule_state = "inactive"


@pytest.fixture
def fake(tmp_path):
    state = _Fake()
    outer = state

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, payload, code=200):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path
            if p.startswith("/api/v1/query"):
                value = outer.up if "up%7Bjob" in p or "up{job" in p else "99.996"
                self._json({"data": {"result": [{"value": [0, value]}]}})
            elif p.startswith("/api/v1/rules"):
                self._json({"data": {"groups": [{"rules": [
                    {"name": "AppDown", "state": outer.rule_state,
                     "duration": 120, "labels": {"severity": "critical"}}]}]}})
            elif p.startswith("/api/v2/alerts"):
                outer._alert_polls += 1
                if (outer.fire_after is not None
                        and outer._alert_polls > outer.fire_after):
                    outer.fire()
                self._json(outer.alerts)
            elif p == "/metrics" and outer.notifications is not None:
                if outer.deliver and outer.rule_state == "firing":
                    outer.notifications += 1
                    outer.deliver = False
                body = ('alertmanager_notifications_total{integration="email"} 0\n'
                        f'alertmanager_notifications_total{{integration="slack"}} {outer.notifications}\n').encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif p == "/health":
                self._json(outer.health)
            elif p.startswith("/recommend/"):
                self.send_response(outer.edge_code)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"[]")
            else:
                self._json({}, 404)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.port = server.server_port
    state.base = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()


@pytest.fixture
def env(tmp_path, fake):
    """A drill environment: fake docker, fake state dir, fake endpoints."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    actions = tmp_path / "docker_actions.log"
    running = tmp_path / "running"
    running.write_text("team24-rec-8082\nteam24-edge-8082\n")

    _executable(bindir / "docker", f"""
        #!/usr/bin/env bash
        echo "$@" >> {actions}
        case "$1" in
          version|info) exit 0 ;;
          inspect)
            # Honour the requested --format: the drill asks only for
            # .State.Status, the watchdog asks for status+health+streak.
            name="${{@: -1}}"
            if grep -qx "$name" {running}; then st=running; else st=exited; fi
            if [[ "$*" == *"State.Health"* ]]; then echo "$st none 0"; else echo "$st"; fi ;;
          stop)  grep -vx "$2" {running} > {running}.tmp; mv {running}.tmp {running} ;;
          start) echo "$2" >> {running} ;;
          ps)    cat {running} ;;
        esac
        exit 0
    """)

    state_dir = tmp_path / "watchdog"
    state_dir.mkdir()
    evidence = tmp_path / "evidence"

    environ = dict(os.environ)
    environ.update({
        "PATH": f"{bindir}:{environ['PATH']}",
        "WATCHDOG_STATE_DIR": str(state_dir),
        "EVIDENCE_DIR": str(evidence),
        "PROM_URL": fake.base,
        "ALERTMANAGER_URL": fake.base,
        "HEALTH_URL": f"{fake.base}/health",
        # Drive the flow without real waiting; production uses the defaults.
        "POLL_ALERT_S": "1",
        "POLL_RECOVER_S": "1",
        "WATCHDOG_GRACE_S": "3",
        "HEALTH_GRACE_S": "3",
        "RESOLVE_GRACE_S": "3",
        "NOTIFY_WAIT_S": "3",
        "POLL_NOTIFY_S": "1",
    })
    return type("Env", (), {
        "environ": environ, "state_dir": state_dir, "evidence": evidence,
        "actions": actions, "running": running, "fake": fake,
        "pause": state_dir / "pause", "tmp": tmp_path,
    })


def run_drill(env, *args, timeout=120):
    return subprocess.run(["bash", DRILL, *args], env=env.environ,
                          capture_output=True, text=True, timeout=timeout)


def timeline(env):
    runs = sorted(env.evidence.glob("*/timeline.json"))
    assert runs, "no timeline.json written"
    return json.loads(runs[-1].read_text())


def docker_actions(env):
    if not env.actions.exists():
        return []
    return [l.strip() for l in env.actions.read_text().splitlines() if l.strip()]


# ------------------------------------------------------- pre-flight guards ---

class TestPreflight:
    def test_dry_run_changes_nothing(self, env):
        r = run_drill(env, "--dry-run")
        assert r.returncode == 0, r.stderr
        assert "nothing was changed" in r.stderr
        assert not env.pause.exists()
        assert not any(a.startswith("stop") for a in docker_actions(env))

    def test_refuses_when_a_pause_file_already_exists(self, env):
        """Someone else is mid-maintenance; two operators at once is the risk."""
        env.pause.write_text("")
        r = run_drill(env, "--dry-run")
        assert r.returncode != 0
        assert "already exists" in r.stderr
        # Must not delete the other operator's pause file.
        assert env.pause.exists()

    def test_refuses_when_the_app_is_already_degraded(self, env):
        env.fake.health = {"status": "degraded"}
        r = run_drill(env, "--dry-run")
        assert r.returncode != 0
        assert "not ok" in r.stderr
        assert not env.pause.exists()

    def test_refuses_when_health_is_unreachable(self, env):
        env.environ["HEALTH_URL"] = "http://127.0.0.1:1/health"
        r = run_drill(env, "--dry-run")
        assert r.returncode != 0
        assert not env.pause.exists()

    def test_refuses_when_the_app_container_is_not_running(self, env):
        env.running.write_text("team24-edge-8082\n")
        r = run_drill(env, "--dry-run")
        assert r.returncode != 0
        assert "not running" in r.stderr

    def test_refuses_when_the_edge_is_not_running(self, env):
        """Without the edge there is no fallback, so graders would see errors."""
        env.running.write_text("team24-rec-8082\n")
        r = run_drill(env, "--dry-run")
        assert r.returncode != 0
        assert "not running" in r.stderr

    def test_refuses_when_the_state_dir_is_missing(self, env):
        env.environ["WATCHDOG_STATE_DIR"] = str(env.tmp / "nope")
        r = run_drill(env, "--dry-run")
        assert r.returncode != 0
        assert "does not exist" in r.stderr

    def test_refuses_when_the_state_dir_is_not_writable(self, env):
        env.state_dir.chmod(0o555)
        try:
            r = run_drill(env, "--dry-run")
            assert r.returncode != 0
            assert "cannot write" in r.stderr
        finally:
            env.state_dir.chmod(0o755)

    def test_state_dir_override_is_honoured(self, env, tmp_path):
        """--sudo exists because the state dir lives in another user's home."""
        other = tmp_path / "elsewhere"
        other.mkdir()
        r = run_drill(env, "--dry-run", "--state-dir", str(other))
        assert r.returncode == 0, r.stderr
        assert str(other) in r.stderr

    def test_sudo_mode_fails_cleanly_without_a_cached_credential(self, env):
        """A drill must never block on a password prompt mid-outage."""
        bindir = env.tmp / "bin"
        _executable(bindir / "sudo", """
            #!/usr/bin/env bash
            # Mimic `sudo -n` with no cached credential.
            [[ "$1" == "-n" ]] && { echo "sudo: a password is required" >&2; exit 1; }
            exit 1
        """)
        r = run_drill(env, "--dry-run", "--sudo")
        assert r.returncode != 0
        assert "sudo -v" in r.stderr
        assert not env.pause.exists()

    def test_sudo_mode_runs_when_the_credential_is_cached(self, env):
        bindir = env.tmp / "bin"
        _executable(bindir / "sudo", """
            #!/usr/bin/env bash
            [[ "$1" == "-n" ]] && shift
            [[ "$1" == "true" ]] && exit 0
            exec "$@"
        """)
        r = run_drill(env, "--dry-run", "--sudo")
        assert r.returncode == 0, r.stderr
        assert "using sudo" in r.stderr

    def test_rejects_unknown_arguments(self, env):
        r = run_drill(env, "--wat")
        assert r.returncode == 2

    def test_help_does_not_need_docker_or_the_network(self, tmp_path):
        r = subprocess.run(["bash", DRILL, "--help"], capture_output=True,
                           text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
        assert r.returncode == 0
        assert "drill" in r.stdout.lower()


# ------------------------------------------------------------- happy path ---

class TestSuccessfulDrill:
    def test_full_drill_records_a_timeline_and_cleans_up(self, env):
        env.fake.fire_after = 0          # alert fires on the first poll
        r = run_drill(env)
        assert r.returncode == 0, r.stderr

        t = timeline(env)
        assert t["timeline_utc"]["stopped"]
        assert t["timeline_utc"]["alert_firing"]
        assert t["durations_s"]["stop_to_alert"] is not None
        assert t["detected_by"] == "AppDown"
        assert t["pause_file_left_behind"] is False

        # The invariant: no pause file survives the run.
        assert not env.pause.exists()

    def test_only_the_app_container_is_ever_stopped(self, env):
        env.fake.fire_after = 0
        run_drill(env)
        stops = [a for a in docker_actions(env) if a.startswith("stop")]
        assert stops, "the drill never stopped anything"
        assert all("team24-rec-8082" in s for s in stops)
        assert not any("edge" in s for s in stops)
        assert not any(a.startswith(("rm", "kill", "restart")) for a in docker_actions(env))

    def test_the_app_is_running_again_at_the_end(self, env):
        env.fake.fire_after = 0
        run_drill(env)
        assert "team24-rec-8082" in env.running.read_text()

    def test_records_that_graders_kept_getting_200_through_the_edge(self, env):
        env.fake.fire_after = 0
        run_drill(env)
        impact = timeline(env)["grader_impact"]
        assert impact["edge_http_during_outage"] == "200"
        assert impact["edge_probes_200_during_outage"] >= 1

    def test_separates_scrape_latency_from_the_alerts_for_clause(self, env):
        """The 2-minute wait is the alert's own `for:`, not slow detection."""
        env.fake.rule_state = "pending"
        env.fake.fire_after = 1
        run_drill(env)
        d = timeline(env)["durations_s"]
        assert d["stop_to_rule_pending"] is not None
        assert d["stop_to_alert"] >= d["stop_to_rule_pending"]


# ------------------------------------------------------- failure handling ---

class TestFailuresStillRecover:
    def test_aborts_and_recovers_when_the_edge_fallback_fails(self, env):
        """If graders would see errors, the drill is no longer safe: abort."""
        env.fake.edge_code = 502
        r = run_drill(env)
        assert r.returncode != 0
        assert "edge fallback did not answer 200" in r.stderr
        assert not env.pause.exists()
        assert "team24-rec-8082" in env.running.read_text()

    def test_no_alert_within_the_timeout_is_reported_not_hidden(self, env):
        env.fake.fire_after = None       # never fires
        r = run_drill(env, "--timeout-s", "4")
        assert "NO alert" in r.stderr
        t = timeline(env)
        assert t["timeline_utc"]["alert_firing"] is None
        assert t["durations_s"]["stop_to_alert"] is None
        # A missing alert is a finding, but recovery must still happen.
        assert not env.pause.exists()
        assert "team24-rec-8082" in env.running.read_text()

    def test_falls_back_to_a_manual_start_when_the_watchdog_is_absent(self, env):
        """Nothing restarts the container here, so the script must do it."""
        env.fake.fire_after = 0
        r = run_drill(env)
        assert r.returncode == 0, r.stderr
        assert timeline(env)["recovered_by"] == "manual docker start"
        assert "team24-rec-8082" in env.running.read_text()

    def test_pause_file_is_removed_even_on_sigint(self, env):
        """A drill interrupted by Ctrl-C must not leave the watchdog paused."""
        env.fake.fire_after = None
        proc = subprocess.Popen(["bash", DRILL, "--timeout-s", "120"],
                                env=env.environ, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        deadline = __import__("time").monotonic() + 30
        while __import__("time").monotonic() < deadline:
            if env.pause.exists():
                break
            __import__("time").sleep(0.2)
        else:
            proc.kill()
            pytest.fail("the drill never created the pause file")

        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=60)
        assert not env.pause.exists(), "SIGINT left the watchdog paused"


# --------------------------------------------- the alert must be delivered ---

class TestDelivery:
    """Drill 1 (2026-11-18 02:15 UTC) recovered the moment AppDown fired, so the
    alert resolved inside Alertmanager's 30 s group_wait and never reached Slack."""

    def test_keeps_the_app_down_until_the_notification_is_sent(self, env):
        env.fake.notifications = 91
        env.fake.fire_after = 1          # fire after the pre-flight poll
        r = run_drill(env)
        assert r.returncode == 0, r.stderr
        t = timeline(env)
        assert t["timeline_utc"]["notification_sent"] is not None, r.stderr
        assert t["durations_s"]["stop_to_notification"] is not None
        assert "NOTIFICATION SENT" in r.stderr and "91 -> 92" in r.stderr
        # Recovery starts only after the delivery was confirmed.
        assert r.stderr.index("NOTIFICATION SENT") < r.stderr.index("removing the watchdog pause file")
        assert not env.pause.exists()

    def test_an_undelivered_alert_is_reported_and_the_app_still_recovers(self, env):
        env.fake.notifications = 91
        env.fake.deliver = False
        env.fake.fire_after = 1
        r = run_drill(env)
        assert "no notification left Alertmanager" in r.stderr
        assert timeline(env)["timeline_utc"]["notification_sent"] is None
        assert "team24-rec-8082" in env.running.read_text()
        assert not env.pause.exists()

    def test_unreadable_alertmanager_metrics_skip_the_wait(self, env):
        env.fake.fire_after = 0          # notifications None -> /metrics is 404
        r = run_drill(env)
        assert "cannot confirm delivery" in r.stderr
        assert timeline(env)["timeline_utc"]["notification_sent"] is None
