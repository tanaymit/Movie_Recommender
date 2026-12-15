"""monitoring/setup.sh refuses to start when alerts would reach nobody.

docker is replaced by a stub on PATH, so nothing is started.
"""

import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MON = os.path.join(ROOT, "monitoring")


@pytest.fixture
def stack(tmp_path):
    mon = tmp_path / "monitoring"
    mon.mkdir()
    for name in ("setup.sh", "test_rules.sh", ".env.example"):
        shutil.copy(os.path.join(MON, name), mon / name)
    for name in ("prometheus", "alertmanager", "blackbox", "grafana"):
        shutil.copytree(os.path.join(MON, name), mon / name)
    env_file = mon / ".env"
    movies = tmp_path / "movies.jsonl"
    movies.write_text('{"id": "a+1990", "license_cost": 0.1}\n')
    env_file.write_text((mon / ".env.example").read_text() + f"\nMOVIES_JSONL={movies}\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "docker.log"
    stub = bin_dir / "docker"
    stub.write_text(f'#!/bin/sh\necho "$* hash=$CONFIG_HASH_PROMETHEUS,$CONFIG_HASH_ALERTMANAGER,'
                    f'$CONFIG_HASH_BLACKBOX,$CONFIG_HASH_GRAFANA" >> {log}\n')
    stub.chmod(0o755)
    # curl must never reach the real Prometheus on 127.0.0.1:9090.
    curl = bin_dir / "curl"
    curl.write_text("""#!/bin/sh
case "$*" in
  */-/ready*) [ -n "$FAKE_NOT_READY" ] && exit 22; exit 0 ;;
  */api/v1/rules*) echo '{"status":"success","data":{"groups":[{"rules":[{},{},{}]},{"rules":[{}]}]}}' ;;
esac
""")
    curl.chmod(0o755)

    def run(extra_env=None, **dotenv):
        text = env_file.read_text()
        for key, value in dotenv.items():
            text += f"\n{key}={value}\n"
        env_file.write_text(text)
        env = {k: v for k, v in os.environ.items()
               if k not in ("SLACK_WEBHOOK_URL", "ALERT_EMAIL_TO", "SMTP_SMARTHOST",
                            "HEARTBEAT_URL", "ALLOW_NO_NOTIFICATIONS")}
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env.update(extra_env or {})
        res = subprocess.run(["bash", str(mon / "setup.sh")], env=env,
                             capture_output=True, text=True)
        started = log.exists() and " up -d" in log.read_text()
        return res, started

    run.mon, run.log = mon, log
    return run


def test_refuses_without_receiver(stack):
    res, started = stack()
    assert res.returncode == 2 and not started
    assert "NO ALERT RECEIVER CONFIGURED" in res.stderr


def test_allow_no_notifications_from_environment(stack):
    res, started = stack({"ALLOW_NO_NOTIFICATIONS": "1"})
    assert res.returncode == 0 and started
    assert "NO ALERT RECEIVER CONFIGURED" in res.stderr  # still loud


def test_allow_no_notifications_from_env_file(stack):
    res, started = stack(ALLOW_NO_NOTIFICATIONS="1")
    assert res.returncode == 0 and started


def test_slack_webhook_is_enough(stack):
    res, started = stack(SLACK_WEBHOOK_URL='"https://hooks.slack.com/services/T/B/x"')
    assert res.returncode == 0 and started
    assert "NO ALERT RECEIVER" not in res.stderr
    assert "HEARTBEAT_URL is empty" in res.stderr


def test_email_needs_smtp(stack):
    res, started = stack(ALERT_EMAIL_TO="team@example.com")
    assert res.returncode == 2 and not started
    res, started = stack(SMTP_SMARTHOST="smtp.example.com:587",
                         HEARTBEAT_URL="https://hc-ping.com/x")
    assert res.returncode == 0 and started
    assert "WARNING" not in res.stderr


def _hashes(log):
    lines = [ln for ln in log.read_text().splitlines() if " up -d" in ln]
    return [ln.rsplit("hash=", 1)[1].split(",") for ln in lines]


def test_config_change_changes_only_that_services_hash(stack):
    stack({"ALLOW_NO_NOTIFICATIONS": "1"})
    stack({"ALLOW_NO_NOTIFICATIONS": "1"})
    (stack.mon / "prometheus" / "alerts.yml").write_text("# new rule\n")
    res, _ = stack({"ALLOW_NO_NOTIFICATIONS": "1"})
    (first, second, third) = _hashes(stack.log)
    assert all(first) and first == second          # unchanged config: nothing to recreate
    assert third[0] != second[0] and third[1:] == second[1:]   # only Prometheus differs
    (stack.mon / "alertmanager" / "entrypoint.sh").write_text("# changed\n")
    stack({"ALLOW_NO_NOTIFICATIONS": "1"})
    fourth = _hashes(stack.log)[-1]
    assert fourth[1] != third[1] and fourth[0] == third[0] and fourth[2:] == third[2:]


def test_prints_loaded_rule_count_after_start(stack):
    res, started = stack({"ALLOW_NO_NOTIFICATIONS": "1"})
    assert res.returncode == 0 and started
    assert "prometheus ready" in res.stdout
    assert "Prometheus has 4 rules loaded in 2 groups" in res.stdout


def test_fails_when_prometheus_is_not_ready(stack):
    res, _ = stack({"ALLOW_NO_NOTIFICATIONS": "1", "FAKE_NOT_READY": "1", "READY_TIMEOUT": "1"})
    assert res.returncode == 1
    assert "prometheus not ready" in res.stderr


# --- send_test_alert.sh waits for Alertmanager to become ready -----------------

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def _fake_alertmanager(ready_after):
    started = time.monotonic()
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code, body=b""):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/-/ready":
                self._reply(200 if time.monotonic() - started >= ready_after else 503)
            else:
                self._reply(200, b"")  # /metrics: no counters

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            posts.append(self.path)
            self._reply(200, b"{}")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, posts


def _send_test_alert(url, **env):
    full = dict(os.environ, AM_URL=url, WAIT_SECONDS="0", **env)
    return subprocess.run(["bash", os.path.join(MON, "send_test_alert.sh")],
                          env=full, capture_output=True, text=True, timeout=60)


def test_send_test_alert_waits_until_alertmanager_is_ready():
    server, posts = _fake_alertmanager(ready_after=2)
    try:
        result = _send_test_alert(f"http://127.0.0.1:{server.server_address[1]}")
    finally:
        server.shutdown()
    assert posts == ["/api/v2/alerts"]
    assert "Waiting for Alertmanager" in result.stderr
    assert "Test alert sent" in result.stdout


def test_send_test_alert_times_out_with_clear_message():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # Nothing listens here once closed.
    result = _send_test_alert(f"http://127.0.0.1:{port}", READY_TIMEOUT="2")
    assert result.returncode == 1
    assert "Alertmanager not ready" in result.stderr and "after 2s" in result.stderr


def test_missing_movies_file_falls_back_to_an_empty_one(stack):
    res, started = stack({"ALLOW_NO_NOTIFICATIONS": "1"}, MOVIES_JSONL="/nonexistent/movies.jsonl")
    assert res.returncode == 0 and started
    assert "movies file /nonexistent/movies.jsonl not found" in res.stderr
    assert "unpriced" in res.stderr
    assert (stack.mon / ".movies_empty.jsonl").read_text() == ""
