"""
The nginx edge: config rendering (deploy/edge_config.py) and, when Docker and
the pinned nginx image are available, `nginx -t` plus request-level checks
inside a network-less nginx container (no host ports are used).
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import time
import uuid

import pytest

from deploy import edge_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POPULAR = ["the+matrix+1999", "heat+1995", "schindlers+list+1993"]


def _image():
    with open(os.path.join(REPO, "scripts", "deploy_docker.sh")) as f:
        return re.search(r'EDGE_IMAGE="\$\{EDGE_IMAGE:-([^}]+)\}"', f.read()).group(1)


# --- popular list -------------------------------------------------------------

def test_parse_popular_accepts_movie_ids():
    assert edge_config.parse_popular(",".join(POPULAR) + "\n") == POPULAR


@pytest.mark.parametrize("body", [
    "", "a,b,a", ",".join(f"m{i}" for i in range(21)), 'a,b"; return 500 "x',
    "a,$host", "a b,c", "a,{b}", "a;b", "a,,b", "a\\b", "a,b\nc",
])
def test_parse_popular_rejects_unsafe_or_malformed(body):
    with pytest.raises(edge_config.ConfigError):
        edge_config.parse_popular(body)


def test_pinned_image_is_an_exact_tag():
    assert re.fullmatch(r"nginx:\d+\.\d+\.\d+-alpine", _image())
    with open(os.path.join(REPO, "docker-compose.yml")) as f:
        assert f"image: {_image()}" in f.read(), "compose and deploy_docker.sh pin the same nginx"


# --- rendering, promote, rollback --------------------------------------------

def test_render_writes_a_complete_config(tmp_path):
    meta = edge_config.render(str(tmp_path), "0.0.0.0:8082", 18083, POPULAR)
    assert meta["app_port"] == 18083 and meta["popular_items"] == 3
    assert (tmp_path / "listen.conf").read_text().startswith("listen 0.0.0.0:8082 ")
    upstream = (tmp_path / "upstream.conf").read_text()
    assert "server 127.0.0.1:18083 max_fails=0;" in upstream
    assert "keepalive" not in upstream  # one connection per request (measured; see the docs)
    popular = (tmp_path / "popular.conf").read_text()
    assert f'return 200 "{",".join(POPULAR)}";' in popular and "internal;" in popular
    assert edge_config.read_app_port(str(tmp_path)) == 18083
    for name in edge_config.ALL_FILES:
        assert (tmp_path / name).exists()


def test_render_with_upstream_keepalive(tmp_path):
    edge_config.render(str(tmp_path), "127.0.0.1:8091", 18091, POPULAR, keepalive=16)
    upstream = (tmp_path / "upstream.conf").read_text()
    assert "keepalive 16;" in upstream and "keepalive_timeout 20s;" in upstream


@pytest.mark.parametrize("listen", ["8082", "host:8082", "0.0.0.0:0", "0.0.0.0:99999", "1.2.3.4;x:80"])
def test_render_rejects_bad_listen(tmp_path, listen):
    with pytest.raises(edge_config.ConfigError):
        edge_config.render(str(tmp_path), listen, 18083, POPULAR)


def test_promote_and_rollback_switch_the_live_config(tmp_path):
    conf = str(tmp_path)
    edge_config.render(conf, "0.0.0.0:8082", 18082, POPULAR)
    edge_config.render(os.path.join(conf, ".staging"), "0.0.0.0:8082", 18083, POPULAR)
    edge_config.promote(conf)
    assert edge_config.read_app_port(conf) == 18083
    assert not os.listdir(os.path.join(conf, ".staging"))
    edge_config.rollback(conf)
    assert edge_config.read_app_port(conf) == 18082


def test_promote_refuses_an_incomplete_staging_dir(tmp_path):
    conf = str(tmp_path)
    edge_config.render(conf, "0.0.0.0:8082", 18082, POPULAR)
    os.makedirs(os.path.join(conf, ".staging"))
    (tmp_path / ".staging" / "upstream.conf").write_text("upstream team24_app { server 127.0.0.1:1; }\n")
    with pytest.raises(edge_config.ConfigError):
        edge_config.promote(conf)
    assert edge_config.read_app_port(conf) == 18082


def test_cli_render_from_file_and_reuse(tmp_path):
    popular = tmp_path / "popular.txt"
    popular.write_text(",".join(POPULAR))
    out1, out2 = tmp_path / "a", tmp_path / "b"
    script = os.path.join(REPO, "deploy", "edge_config.py")
    run = lambda *a: subprocess.run(["python3", script, *a], capture_output=True, text=True)
    r = run("render", "--out", str(out1), "--listen", "127.0.0.1:8091", "--app-port", "18091",
            "--popular-file", str(popular))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["popular_items"] == 3
    r = run("render", "--out", str(out2), "--listen", "127.0.0.1:8091", "--app-port", "18092",
            "--popular-from-dir", str(out1))
    assert r.returncode == 0, r.stderr
    assert (out1 / "popular.conf").read_text() == (out2 / "popular.conf").read_text()
    assert run("app-port", "--dir", str(out2)).stdout.strip() == "18092"
    bad = tmp_path / "bad.txt"
    bad.write_text('x"y')
    assert run("render", "--out", str(tmp_path / "c"), "--listen", "127.0.0.1:8091",
               "--app-port", "1", "--popular-file", str(bad)).returncode == 1


def test_server_block_keeps_the_grader_protections():
    """The settings the red-team fixes depend on, so an edit can't drop one silently."""
    with open(os.path.join(REPO, "deploy", "nginx", "team24.conf")) as f:
        conf = f.read()
    for needle in ("client_header_timeout 5s;", "client_body_timeout   5s;", "send_timeout          5s;",
                   "proxy_connect_timeout 100ms;", "proxy_read_timeout    450ms;",
                   "large_client_header_buffers 8 64k;", "proxy_intercept_errors on;",
                   "proxy_method GET;", "proxy_pass_request_headers off;"):
        assert needle in conf, needle
    assert not re.search(r"^\s*(limit_req|limit_conn)\b", conf, re.M), "graders share one IP: no per-IP limits"
    metrics = conf[conf.index("location = /metrics"):]
    metrics = metrics[:metrics.index("}")]
    assert "deny all;" in metrics and "allow 172.16.0.0/12;" in metrics


# --- nginx itself (Docker) ----------------------------------------------------

def _docker():
    if not shutil.which("docker"):
        return None
    if subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
        return lambda *a: ["docker", *a]
    if shutil.which("sg") and subprocess.run(["sg", "docker", "-c", "docker info"],
                                             capture_output=True).returncode == 0:
        return lambda *a: ["sg", "docker", "-c", shlex.join(["docker", *a])]
    return None


@pytest.fixture(scope="module")
def docker():
    cmd = _docker()
    if cmd is None:
        pytest.skip("Docker not available")
    if subprocess.run(cmd("image", "inspect", _image()), capture_output=True).returncode != 0:
        pytest.skip(f"{_image()} not pulled")
    return cmd


def _fake_app(conf_dir, port=9000):
    """A stand-in app inside the same nginx (appended to upstream.conf, test only)."""
    with open(os.path.join(conf_dir, "upstream.conf"), "a") as f:
        f.write(f"""
server {{
    listen 127.0.0.1:{port};
    location = /recommend/80796 {{ return 200 "personal+1,personal+2"; }}
    location = /health {{ return 200 '{{"status": "ok"}}'; }}
    location = /metrics {{ return 200 "team24_requests_total 1\\n"; }}
    location / {{ return 405; }}
}}
""")


def test_nginx_accepts_the_rendered_config(docker, tmp_path):
    conf = str(tmp_path)
    edge_config.render(conf, "0.0.0.0:8082", 18083, POPULAR)
    os.chmod(conf, 0o755)
    r = subprocess.run(docker("run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp",
                              "--user", "101:101", "-v", f"{conf}:/etc/team24-edge:ro",
                              "--entrypoint", "nginx", _image(), "-t", "-c", "/etc/team24-edge/nginx.conf"),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "test is successful" in r.stderr


RAW = {
    "known user": ("GET /recommend/80796 HTTP/1.1\r\nHost: x\r\n\r\n", "personal+1,personal+2"),
    "app answers 405": ("GET /recommend/5 HTTP/1.1\r\nHost: x\r\n\r\n", "popular"),
    "POST becomes GET": ("POST /recommend/80796 HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\nab",
                         "personal+1,personal+2"),
    "garbage": ("GARBAGE\r\n\r\n", "popular"),
    "bad version": ("GET /recommend/80796 HTTP/9.9\r\nHost: x\r\n\r\n", "popular"),
    "TRACE": ("TRACE /recommend/80796 HTTP/1.1\r\nHost: x\r\n\r\n", "popular"),
    "9000-char id": ("GET /recommend/" + "1" * 9000 + " HTTP/1.1\r\nHost: x\r\n\r\n", "popular"),
    "70 KB header": ("GET /recommend/80796 HTTP/1.1\r\nHost: x\r\nX-Big: " + "a" * 70000 + "\r\n\r\n",
                     "popular"),
}


def test_edge_answers_200_with_a_list_for_every_request_shape(docker, tmp_path):
    conf = str(tmp_path / "conf")
    edge_config.render(conf, "127.0.0.1:8080", 9000, POPULAR)
    _fake_app(conf)
    os.chmod(conf, 0o755)
    name = f"t24-edge-test-{uuid.uuid4().hex[:8]}"
    subprocess.run(docker("run", "-d", "--name", name, "--network", "none", "--read-only",
                          "--tmpfs", "/tmp", "--user", "101:101", "-v", f"{conf}:/etc/team24-edge:ro",
                          "--entrypoint", "nginx", _image(), "-c", "/etc/team24-edge/nginx.conf",
                          "-g", "daemon off;"), check=True, capture_output=True)
    try:
        def raw(request):
            for _ in range(50):
                r = subprocess.run(docker("exec", "-i", name, "nc", "-w", "2", "127.0.0.1", "8080"),
                                   input=request.encode(), capture_output=True)
                if r.stdout:
                    return r.stdout.decode("utf-8", "replace")
                time.sleep(0.1)
            return ""

        popular = ",".join(POPULAR)
        for label, (request, expect) in RAW.items():
            response = raw(request)
            status = response.split("\r\n", 1)[0]
            body = response.split("\r\n\r\n", 1)[-1]
            assert status == "HTTP/1.1 200 OK", (label, status)
            assert body == (popular if expect == "popular" else expect), (label, body[:80])
            assert ("X-Team24-Fallback: 1" in response) == (expect == "popular"), label

        assert raw("GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n").split("\r\n\r\n", 1)[-1] \
            == "team24_requests_total 1\n", "loopback may scrape /metrics through the edge"
        assert raw("GET /edge-health HTTP/1.1\r\nHost: x\r\n\r\n").startswith("HTTP/1.1 200")
        assert raw("GET /.team24-edge/popular HTTP/1.1\r\nHost: x\r\n\r\n").startswith("HTTP/1.1 404")

        # App gone: switch the upstream to a dead port and reload.
        edge_config.render(conf, "127.0.0.1:8080", 9001, POPULAR)
        _fake_app(conf)  # still listening on 9000, but nothing on 9001
        # The same reload deploy_docker.sh uses (never `docker kill`: it marks the
        # container manually stopped and unless-stopped then skips it at boot).
        subprocess.run(docker("exec", name, "nginx", "-c", "/etc/team24-edge/nginx.conf", "-s", "reload"), check=True, capture_output=True)
        time.sleep(0.5)
        response = raw("GET /recommend/80796 HTTP/1.1\r\nHost: x\r\n\r\n")
        assert response.startswith("HTTP/1.1 200") and response.endswith(popular)
        assert raw("GET /health HTTP/1.1\r\nHost: x\r\n\r\n").startswith("HTTP/1.1 502"), \
            "/health through the edge reports the app, not the edge"
    finally:
        subprocess.run(docker("rm", "-f", name), capture_output=True)
