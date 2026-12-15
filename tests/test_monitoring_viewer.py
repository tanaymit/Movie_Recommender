"""monitoring/create_viewer.sh against a fake Grafana API (never the real one)."""

import json
import os
import stat
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "monitoring", "create_viewer.sh")


class FakeGrafana(BaseHTTPRequestHandler):
    users = {}       # login -> {"id", "password", "role"}
    calls = []

    def log_message(self, *args):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _authorized(self):
        import base64
        auth = self.headers.get("Authorization", "")
        ok = auth == "Basic " + base64.b64encode(b"admin:secret-admin-pw").decode()
        if not ok:
            self._send(401, {"message": "invalid"})
        return ok

    def handle_any(self):
        if not self._authorized():
            return
        cls = type(self)
        cls.calls.append((self.command, self.path))
        path = self.path.split("?")[0]
        if self.command == "GET" and path == "/api/users/lookup":
            login = self.path.split("loginOrEmail=")[1]
            if login in cls.users:
                return self._send(200, {"id": cls.users[login]["id"], "login": login})
            return self._send(404, {"message": "not found"})
        if self.command == "POST" and path == "/api/admin/users":
            b = self._body()
            cls.users[b["login"]] = {"id": len(cls.users) + 2, "password": b["password"], "role": "Editor"}
            return self._send(200, {"id": cls.users[b["login"]]["id"]})
        if self.command == "PUT" and path.endswith("/password"):
            uid = int(path.split("/")[-2])
            for u in cls.users.values():
                if u["id"] == uid:
                    u["password"] = self._body()["password"]
            return self._send(200, {"message": "ok"})
        if self.command == "PATCH" and path.startswith("/api/org/users/"):
            uid = int(path.rsplit("/", 1)[1])
            for u in cls.users.values():
                if u["id"] == uid:
                    u["role"] = self._body()["role"]
            return self._send(200, {"message": "ok"})
        self._send(404, {"message": "unexpected " + path})

    do_GET = do_POST = do_PUT = do_PATCH = handle_any


@pytest.fixture
def grafana(tmp_path):
    FakeGrafana.users, FakeGrafana.calls = {}, []
    server = HTTPServer(("127.0.0.1", 0), FakeGrafana)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env_file = tmp_path / ".env"
    env_file.write_text("GRAFANA_ADMIN_PASSWORD=secret-admin-pw\nOTHER=1\n")
    env_file.chmod(0o644)

    def run(*args, admin_ok=True):
        env = dict(os.environ, ENV_FILE=str(env_file),
                   GRAFANA_URL=f"http://127.0.0.1:{server.server_port}")
        if not admin_ok:
            env_file.write_text("GRAFANA_ADMIN_PASSWORD=wrong\n")
        return subprocess.run(["bash", SCRIPT, *args], env=env, capture_output=True, text=True)

    run.env_file = env_file
    yield run
    server.shutdown()


def test_creates_a_viewer_prints_the_password_once_and_stores_it(grafana):
    res = grafana("mentor")
    assert res.returncode == 0, res.stderr
    user = FakeGrafana.users["mentor"]
    assert user["role"] == "Viewer"
    assert len(user["password"]) == 20 and user["password"].isalnum()
    assert res.stdout.count(user["password"]) == 1
    env = grafana.env_file.read_text()
    assert f"MENTOR_VIEWER_PASSWORD={user['password']}" in env and "MENTOR_VIEWER_LOGIN=mentor" in env
    assert "OTHER=1" in env and "GRAFANA_ADMIN_PASSWORD=secret-admin-pw" in env
    assert stat.S_IMODE(os.stat(grafana.env_file).st_mode) == 0o600


def test_second_run_is_idempotent_and_reveals_nothing(grafana):
    grafana("mentor")
    password = FakeGrafana.users["mentor"]["password"]
    res = grafana("mentor")
    assert res.returncode == 0 and "already exists" in res.stdout
    assert password not in res.stdout and FakeGrafana.users["mentor"]["password"] == password
    assert grafana.env_file.read_text().count("MENTOR_VIEWER_PASSWORD=") == 1


def test_existing_user_is_forced_back_to_viewer_and_password_can_be_reset(grafana):
    grafana("mentor")
    FakeGrafana.users["mentor"]["role"] = "Admin"
    old = FakeGrafana.users["mentor"]["password"]
    assert grafana("mentor").returncode == 0 and FakeGrafana.users["mentor"]["role"] == "Viewer"
    res = grafana("mentor", "--reset-password")
    new = FakeGrafana.users["mentor"]["password"]
    assert res.returncode == 0 and new != old and new in res.stdout
    assert grafana.env_file.read_text().count("MENTOR_VIEWER_PASSWORD=") == 1


def test_bad_login_and_bad_admin_password(grafana):
    assert grafana("a b").returncode == 64 and grafana().returncode == 64
    res = grafana("mentor", admin_ok=False)
    assert res.returncode == 1 and "rejected the admin credentials" in res.stderr
    assert "mentor" not in FakeGrafana.users


def test_admin_password_is_not_on_the_curl_command_line():
    text = open(SCRIPT).read()
    assert "-K -" in text and "-u " not in text and "--user" not in text
