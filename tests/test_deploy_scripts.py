"""
Deploy tooling without touching Docker or the real crontab: gunicorn's
metrics compaction, deploy/install_watchdog.sh (fake crontab),
deploy/watchdog.sh and scripts/deploy_docker.sh --dry-run (fake docker).
"""

import importlib.util
import os
import stat
import subprocess
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _executable(path, text):
    path.write_text(textwrap.dedent(text))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# --- gunicorn: dead workers' metric files are folded, not accumulated --------

def _gunicorn_conf(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    spec = importlib.util.spec_from_file_location("team24_gunicorn_conf",
                                                  os.path.join(REPO, "deploy", "gunicorn.conf.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _totals(path):
    from prometheus_client import CollectorRegistry, multiprocess
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(path))
    return {(s.name, tuple(sorted(s.labels.items()))): s.value
            for metric in registry.collect() for s in metric.samples}


def _write(path, typ, pid, values):
    """values: [(metric, sample, labels, value), ...]"""
    from prometheus_client.mmap_dict import MmapedDict, mmap_key
    d = MmapedDict(str(path / f"{typ}_{pid}.db"))
    for metric, sample, labels, value in values:
        d.write_value(mmap_key(metric, sample, list(labels), list(labels.values()), "help"), value, 0.0)
    d.close()


def test_gunicorn_defaults_and_overrides(monkeypatch):
    conf = _gunicorn_conf(monkeypatch)
    assert (conf.workers, conf.threads, conf.keepalive) == (2, 16, 0)
    assert conf.bind == "0.0.0.0:8082"
    monkeypatch.setenv("GUNICORN_BIND", "127.0.0.1:18082")
    monkeypatch.setenv("GUNICORN_THREADS", "8")
    conf = _gunicorn_conf(monkeypatch)
    assert (conf.bind, conf.threads) == ("127.0.0.1:18082", 8)


def test_dead_worker_metrics_are_compacted_with_totals_kept(monkeypatch, tmp_path):
    conf = _gunicorn_conf(monkeypatch)
    route = {"route": "known"}
    for pid in (101, 102, 103):
        _write(tmp_path, "counter", pid, [("team24_requests", "team24_requests_total", route, pid)])
        _write(tmp_path, "histogram", pid, [
            ("team24_latency", "team24_latency_bucket", {**route, "le": "0.1"}, 1.0),
            ("team24_latency", "team24_latency_sum", route, 0.05)])
    before = _totals(tmp_path)

    conf.compact_dead_worker(101, str(tmp_path))
    conf.compact_dead_worker(102, str(tmp_path))
    conf.compact_dead_worker(999, str(tmp_path))  # never existed: a no-op

    assert sorted(os.listdir(tmp_path)) == ["counter_103.db", "counter_archive.db",
                                            "histogram_103.db", "histogram_archive.db"]
    assert _totals(tmp_path) == pytest.approx(before)
    assert before[("team24_requests_total", (("route", "known"),))] == 101 + 102 + 103


def test_child_exit_compacts_and_drops_live_gauges(monkeypatch, tmp_path):
    conf = _gunicorn_conf(monkeypatch)
    monkeypatch.setattr(conf, "PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    _write(tmp_path, "counter", 7, [("c", "c_total", {}, 3.0)])
    _write(tmp_path, "gauge_livemax", 7, [("g", "g", {}, 1.0)])

    class Worker:
        pid = 7

    conf.child_exit(None, Worker())
    assert sorted(os.listdir(tmp_path)) == ["counter_archive.db"]


# --- install_watchdog.sh ------------------------------------------------------

@pytest.fixture
def fake_crontab(tmp_path):
    store = tmp_path / "crontab.txt"
    script = _executable(tmp_path / "crontab", f"""\
        #!/usr/bin/env bash
        store={store}
        case "$1" in
            -l) [ -f "$store" ] && cat "$store" || {{ echo "no crontab for test" >&2; exit 1; }} ;;
            -r) rm -f "$store" ;;
            -) cat > "$store" ;;
        esac
        """)
    return script, store


def _install(fake, *args):
    script, _ = fake
    return subprocess.run(["bash", os.path.join(REPO, "deploy", "install_watchdog.sh"), *args],
                          env={**os.environ, "CRONTAB": str(script), "XDG_RUNTIME_DIR": "/run/user/4242"},
                          capture_output=True, text=True)


def test_install_watchdog_is_idempotent_and_keeps_other_entries(fake_crontab):
    _, store = fake_crontab
    store.write_text("0 3 * * * echo unrelated\n")
    assert _install(fake_crontab).returncode == 0
    assert _install(fake_crontab).returncode == 0
    lines = store.read_text().splitlines()
    assert lines[0] == "0 3 * * * echo unrelated"
    ours = [l for l in lines if l.endswith("# team24-watchdog:team24-rec-8082")]
    assert len(ours) == 1 and len(lines) == 2
    assert "deploy/watchdog.sh team24-rec-8082,team24-edge-8082 4 600" in ours[0]
    assert "XDG_RUNTIME_DIR=/run/user/4242" in ours[0], "cron must see the deploy lock directory"
    assert ours[0].startswith("* * * * * cd ") and "%" not in ours[0]

    assert _install(fake_crontab, "--uninstall").returncode == 0
    assert store.read_text().splitlines() == ["0 3 * * * echo unrelated"]


def test_install_watchdog_dry_run_and_test_ports(fake_crontab):
    _, store = fake_crontab
    r = _install(fake_crontab, "--dry-run", "--port", "8092", "--name", "t24-rec", "--edge-name", "t24-edge")
    assert r.returncode == 0 and not store.exists()
    assert "deploy/watchdog.sh t24-rec,t24-edge 4 600" in r.stdout
    assert _install(fake_crontab, "--name", "bad name;rm").returncode == 2
    # Uninstalling the only entry removes the crontab.
    _install(fake_crontab)
    _install(fake_crontab, "--uninstall")
    assert not store.exists()


# --- watchdog.sh (fake docker) -----------------------------------------------

@pytest.fixture
def fake_docker(tmp_path):
    """`docker` that reports states from $FAKE_DIR/<name>.state and logs actions."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _executable(bindir / "docker", """\
        #!/usr/bin/env bash
        echo "$*" >> "$FAKE_DIR/calls"
        case "$1" in
            info) exit 0 ;;
            inspect)
                name="${@: -1}"
                [ -f "$FAKE_DIR/$name.state" ] || exit 1
                cat "$FAKE_DIR/$name.state" ;;
            start|restart|unpause) exit 0 ;;
            ps) cat "$FAKE_DIR/ps" 2>/dev/null ;;
        esac
        """)
    return bindir, tmp_path


def _watchdog(fake, *args, lock_dir=None):
    bindir, root = fake
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_DIR": str(root),
           "WATCHDOG_STATE_DIR": str(root / "state"), "XDG_RUNTIME_DIR": str(lock_dir or root)}
    return subprocess.run(["bash", os.path.join(REPO, "deploy", "watchdog.sh"), *args],
                          env=env, capture_output=True, text=True)


def _calls(fake):
    path = fake[1] / "calls"
    return [c for c in path.read_text().splitlines() if not c.startswith(("info", "inspect"))] \
        if path.exists() else []


def test_watchdog_starts_exited_and_restarts_unhealthy(fake_docker):
    root = fake_docker[1]
    (root / "app.state").write_text("exited none 0\n")
    (root / "edge.state").write_text("running healthy 0\n")
    r = _watchdog(fake_docker, "app,edge", "4")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _calls(fake_docker) == ["start app"]
    assert "app: exited; starting it" in r.stdout

    (root / "calls").unlink()
    (root / "app.state").write_text("running unhealthy 5\n")
    _watchdog(fake_docker, "app,edge", "4")
    assert _calls(fake_docker) == ["restart -t 20 app"]
    # Rate limit: a second unhealthy run within the interval doesn't restart again.
    (root / "calls").unlink()
    r = _watchdog(fake_docker, "app,edge", "4")
    assert _calls(fake_docker) == [] and "not restarting again" in r.stdout


def test_watchdog_skips_during_deploy_and_when_paused(fake_docker):
    root = fake_docker[1]
    (root / "app.state").write_text("exited none 0\n")
    lock = root / "team24-deploy-app.lock"
    holder = subprocess.Popen(["flock", str(lock), "sleep", "5"])
    try:
        for _ in range(50):
            if lock.exists() and subprocess.run(["flock", "-n", str(lock), "true"]).returncode != 0:
                break
        assert _watchdog(fake_docker, "app").returncode == 0
        assert _calls(fake_docker) == []
    finally:
        holder.kill()
        holder.wait()
    (root / "state").mkdir(exist_ok=True)
    (root / "state" / "pause").touch()
    assert _watchdog(fake_docker, "app").returncode == 0
    assert _calls(fake_docker) == []


def test_watchdog_reports_a_missing_container(fake_docker):
    r = _watchdog(fake_docker, "nothere")
    assert r.returncode == 1 and "no such container" in r.stdout


def test_watchdog_old_single_container_usage_still_works(fake_docker):
    root = fake_docker[1]
    (root / "team24-rec-8082.state").write_text("running healthy 0\n")
    assert _watchdog(fake_docker, "team24-rec-8082", "4").returncode == 0
    assert _calls(fake_docker) == []


# --- deploy_docker.sh --dry-run (fake docker and ss) --------------------------

@pytest.fixture
def bundle(tmp_path):
    d = tmp_path / "bundle"
    d.mkdir()
    for name in ("model_b_content.pkl", "cold_start.pkl"):
        (d / name).write_bytes(b"x")
        (d / name).chmod(0o644)
    (d / "VERSION").write_text("v-test\n")
    (d / "VERSION").chmod(0o644)
    return d


def _dry_run(fake, bundle, ps, inspect, *extra):
    bindir, root = fake
    (root / "ps").write_text(ps)
    _executable(bindir / "docker", f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{root}/calls"
        case "$1" in
            info) exit 0 ;;
            ps) cat "{root}/ps" ;;
            inspect)
                case "$*" in
                    *PortBindings*) echo "{inspect}" ;;
                    *State.Running*) grep -qx "${{@: -1}}" "{root}/ps" && echo true || exit 1 ;;
                esac ;;
            *) echo "unexpected docker $*" >&2; exit 99 ;;
        esac
        """)
    _executable(bindir / "ss", "#!/usr/bin/env bash\nexit 0\n")  # every port free
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "TEAM24_EDGE_DIR": str(root / "edge")}
    # Both have env-var defaults, so a developer's own shell must not leak in.
    env.pop("TEAM24_PROFILES_DIR", None)
    env.pop("TEAM24_REQUEST_LOG_DIR", None)
    return subprocess.run(["bash", os.path.join(REPO, "scripts", "deploy_docker.sh"),
                           "--model-dir", str(bundle), "--port", "8082", "--bind", "0.0.0.0",
                           "--tag", "test", "--dry-run", *extra],
                          env=env, capture_output=True, text=True, cwd=REPO)


def test_dry_run_plans_the_migration_from_the_direct_layout(fake_docker, bundle):
    r = _dry_run(fake_docker, bundle, "team24-rec-8082\n", "0.0.0.0:8082 ")
    assert r.returncode == 0, r.stderr
    assert "Layout:    direct" in r.stdout and "MIGRATION" in r.stdout
    assert "start team24-rec-8082-next on 127.0.0.1:18082" in r.stdout
    assert "Dry run: nothing changed." in r.stdout
    actions = [c for c in _calls(fake_docker) if not c.startswith(("ps", "info"))]
    assert actions == [], f"dry run must not change anything: {actions}"


def test_dry_run_plans_blue_green_behind_a_running_edge(fake_docker, bundle):
    r = _dry_run(fake_docker, bundle, "team24-rec-8082\nteam24-edge-8082\n", "127.0.0.1:18082 ")
    assert r.returncode == 0, r.stderr
    assert "Layout:    edge (team24-rec-8082 on 127.0.0.1:18082), edge team24-edge-8082 running" in r.stdout
    assert "start team24-rec-8082-next on 127.0.0.1:18083" in r.stdout
    assert "reload team24-edge-8082 (no gap)" in r.stdout


def test_dry_run_on_a_fresh_host_and_custom_ports(fake_docker, bundle):
    r = _dry_run(fake_docker, bundle, "", "", "--app-ports", "18091 18092")
    assert r.returncode == 0, r.stderr
    assert "Layout:    fresh" in r.stdout and "127.0.0.1:18091" in r.stdout


def test_no_edge_refuses_when_an_edge_exists(fake_docker, bundle):
    r = _dry_run(fake_docker, bundle, "team24-rec-8082\nteam24-edge-8082\n", "127.0.0.1:18082 ", "--no-edge")
    assert r.returncode == 1 and "edge container serves :8082" in r.stderr


def test_unknown_layout_is_refused(fake_docker, bundle):
    r = _dry_run(fake_docker, bundle, "team24-rec-8082\n", "127.0.0.1:9999 ")
    assert r.returncode == 1 and "publishes neither" in r.stderr


def test_help_lists_every_option():
    out = subprocess.run(["bash", os.path.join(REPO, "scripts", "deploy_docker.sh"), "--help"],
                         capture_output=True, text=True).stdout
    for flag in ("--model-dir", "--port", "--bind", "--name", "--tag", "--users", "--train-data",
                 "--latency", "--no-build", "--no-cold-start", "--candidate-port", "--verify-only",
                 "--env", "--dry-run", "--edge-name", "--edge-dir", "--app-ports", "--edge-image",
                 "--no-edge", "--profiles-dir", "--request-log-dir"):
        assert flag in out, flag


# --- deploy_docker.sh --profiles-dir -------------------------------------------

def _run_logged(fake, bundle, *extra, env=None):
    """--verify-only with a fake docker that logs `docker run` and a verifier that fails fast."""
    bindir, root = fake
    _executable(bindir / "docker", f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{root}/calls"
        case "$1" in
            info|run|rm|logs) exit 0 ;;
            ps) exit 0 ;;
            *) exit 0 ;;
        esac
        """)
    real = subprocess.run(["which", "python3"], capture_output=True, text=True).stdout.strip()
    _executable(bindir / "python3", f"""\
        #!/usr/bin/env bash
        case "$*" in *verify_service*) exit 1 ;; esac
        exec {real} "$@"
        """)
    full = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "TEAM24_EDGE_DIR": str(root / "edge")}
    full.pop("TEAM24_PROFILES_DIR", None)
    full.pop("TEAM24_REQUEST_LOG_DIR", None)
    full.update(env or {})
    return subprocess.run(["bash", os.path.join(REPO, "scripts", "deploy_docker.sh"),
                           "--model-dir", str(bundle), "--port", "8082", "--tag", "test", "--no-build",
                           "--verify-only", "--users", "1 2", "--latency", "0", *extra],
                          env=full, capture_output=True, text=True, cwd=REPO)


def _docker_run_lines(fake):
    return [c for c in _calls(fake) if c.startswith("run ")]


def test_profiles_dir_is_mounted_read_only_with_the_env(fake_docker, bundle, tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "profiles.sqlite").write_bytes(b"x")
    (profiles / "profiles.sqlite").chmod(0o644)
    _run_logged(fake_docker, bundle, "--profiles-dir", str(profiles))
    (line,) = _docker_run_lines(fake_docker)
    assert f"--mount type=bind,source={profiles},target=/profiles,readonly" in line
    assert "-e COLD_START_PROFILES_DB=/profiles/profiles.sqlite" in line
    assert f"team24.profiles_dir={profiles}" in line


def test_profiles_dir_default_comes_from_the_environment(fake_docker, bundle, tmp_path):
    profiles = tmp_path / "p"
    profiles.mkdir()
    (profiles / "profiles.sqlite").write_bytes(b"x")
    _run_logged(fake_docker, bundle, env={"TEAM24_PROFILES_DIR": str(profiles)})
    assert "target=/profiles,readonly" in _docker_run_lines(fake_docker)[0]


def test_profiles_dir_without_a_db_warns_and_keeps_the_bundle_db(fake_docker, bundle, tmp_path):
    profiles = tmp_path / "empty"
    profiles.mkdir()
    r = _run_logged(fake_docker, bundle, "--profiles-dir", str(profiles))
    (line,) = _docker_run_lines(fake_docker)
    assert "WARNING" in r.stderr and "profiles.sqlite does not exist yet" in r.stderr
    assert "COLD_START_PROFILES_DB" not in line


def test_without_profiles_dir_nothing_changes(fake_docker, bundle):
    _run_logged(fake_docker, bundle)
    (line,) = _docker_run_lines(fake_docker)
    assert "/profiles" not in line and "COLD_START_PROFILES_DB" not in line


def test_missing_profiles_dir_is_an_error(fake_docker, bundle, tmp_path):
    r = _run_logged(fake_docker, bundle, "--profiles-dir", str(tmp_path / "nope"))
    assert r.returncode == 1 and "does not exist" in r.stderr and not _docker_run_lines(fake_docker)


def test_dry_run_mentions_the_profiles_dir(fake_docker, bundle, tmp_path):
    (tmp_path / "pp").mkdir()
    r = _dry_run(fake_docker, bundle, "", "", "--profiles-dir", str(tmp_path / "pp"))
    assert r.returncode == 0 and "Profiles:" in r.stdout


# --- deploy_docker.sh --request-log-dir ----------------------------------------

def _writable_log_dir(tmp_path, name="request-log"):
    """A directory the container's uid 10001 could write to."""
    directory = tmp_path / name
    directory.mkdir()
    directory.chmod(0o2777)
    return directory


def test_request_log_dir_is_mounted_read_write_with_the_env(fake_docker, bundle, tmp_path):
    log = _writable_log_dir(tmp_path)
    _run_logged(fake_docker, bundle, "--request-log-dir", str(log))
    (line,) = _docker_run_lines(fake_docker)
    # No `,readonly` here, unlike /models and /profiles: the app writes to it.
    assert f"--mount type=bind,source={log},target=/request-log" in line
    assert "target=/request-log,readonly" not in line
    assert "-e REQUEST_LOG_DIR=/request-log" in line
    assert f"team24.request_log_dir={log}" in line


def test_request_log_dir_default_comes_from_the_environment(fake_docker, bundle, tmp_path):
    log = _writable_log_dir(tmp_path, "from-env")
    _run_logged(fake_docker, bundle, env={"TEAM24_REQUEST_LOG_DIR": str(log)})
    assert "target=/request-log" in _docker_run_lines(fake_docker)[0]


def test_without_request_log_dir_nothing_changes(fake_docker, bundle):
    _run_logged(fake_docker, bundle)
    (line,) = _docker_run_lines(fake_docker)
    assert "/request-log" not in line and "REQUEST_LOG_DIR" not in line


def test_missing_request_log_dir_is_an_error(fake_docker, bundle, tmp_path):
    r = _run_logged(fake_docker, bundle, "--request-log-dir", str(tmp_path / "nope"))
    assert r.returncode == 1 and "does not exist" in r.stderr
    assert not _docker_run_lines(fake_docker)


def test_a_log_dir_the_container_cannot_write_is_refused_with_the_fix(fake_docker, bundle, tmp_path):
    # Caught at deploy time on purpose: the app would otherwise start, disable
    # its own log, and collect nothing for the whole experiment.
    log = tmp_path / "not-writable"
    log.mkdir()
    log.chmod(0o755)
    r = _run_logged(fake_docker, bundle, "--request-log-dir", str(log))
    assert r.returncode == 1 and "not writable by the container" in r.stderr
    assert "chmod 2777" in r.stderr
    assert not _docker_run_lines(fake_docker)


def test_dry_run_mentions_the_request_log(fake_docker, bundle, tmp_path):
    log = _writable_log_dir(tmp_path, "rl")
    r = _dry_run(fake_docker, bundle, "", "", "--request-log-dir", str(log))
    assert r.returncode == 0 and "Request log:" in r.stdout


# --- install_profile_refresh.sh -------------------------------------------------

def _install_refresh(fake, *args, tz="UTC", env=None):
    script, _ = fake
    full = {**os.environ, "CRONTAB": str(script), "TZ": tz}
    full.pop("TEAM24_PROFILES_DIR", None)
    full.update(env or {})
    return subprocess.run(["bash", os.path.join(REPO, "deploy", "install_profile_refresh.sh"), *args],
                          env=full, capture_output=True, text=True)


def test_install_profile_refresh_is_idempotent_and_keeps_other_entries(fake_crontab):
    _, store = fake_crontab
    store.write_text("0 3 * * * echo unrelated\n")
    assert _install_refresh(fake_crontab).returncode == 0
    assert _install_refresh(fake_crontab).returncode == 0
    lines = store.read_text().splitlines()
    ours = [l for l in lines if l.endswith("# team24-profile-refresh:team24-rec-8082")]
    assert lines[0] == "0 3 * * * echo unrelated" and len(ours) == 1 and len(lines) == 2
    assert ours[0].startswith("30 9 * * * cd ") and "%" not in ours[0]
    assert "scripts/refresh_profiles.sh >> logs/profile_refresh.log 2>&1" in ours[0]
    assert _install_refresh(fake_crontab, "--uninstall").returncode == 0
    assert store.read_text().splitlines() == ["0 3 * * * echo unrelated"]


def test_install_profile_refresh_converts_utc_to_the_local_zone(fake_crontab):
    r = _install_refresh(fake_crontab, "--dry-run", tz="Asia/Kolkata")   # UTC+5:30, no DST
    assert "\n0 15 * * * cd " in r.stdout and "09:30 UTC = 15:00 local" in r.stdout
    r = _install_refresh(fake_crontab, "--dry-run", "--time", "10:15", tz="America/Los_Angeles")
    assert ("\n15 2 * * * cd " in r.stdout) or ("\n15 3 * * * cd " in r.stdout)   # PDT or PST


def test_install_profile_refresh_dry_run_options_and_validation(fake_crontab):
    _, store = fake_crontab
    r = _install_refresh(fake_crontab, "--dry-run", "--container", "t24-rec", "--dir", "/data/p",
                         "--max-requests", "20")
    assert r.returncode == 0 and not store.exists()
    assert "TEAM24_PROFILES_DIR=/data/p PROFILES_CONTAINER=t24-rec " in r.stdout
    assert "refresh_profiles.sh --max-requests 20 " in r.stdout
    for bad in (["--time", "25:00"], ["--container", "x;rm"], ["--max-requests", "a"]):
        assert _install_refresh(fake_crontab, *bad).returncode == 2
    assert not store.exists()
    _install_refresh(fake_crontab)
    _install_refresh(fake_crontab, "--uninstall")
    assert not store.exists()


# --- deploy_docker.sh: edge reload and restart policy ---------------------------

def _deploy_script():
    with open(os.path.join(REPO, "scripts", "deploy_docker.sh")) as f:
        return f.read()


def _code_lines(text):
    return [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]


def test_edge_is_reloaded_with_exec_never_docker_kill():
    """`docker kill` (any signal) sets HasBeenManuallyStopped, so unless-stopped
    skips the container after a reboot."""
    lines = _code_lines(_deploy_script())
    assert not [l for l in lines if "docker kill -s" in l or ('docker kill' in l and "EDGE_NAME" in l)]
    # The only remaining `docker kill` is the old direct-layout app in the migration gap.
    assert [l for l in lines if "docker kill" in l] == ['[ -n "$old" ] && docker kill "$old" >/dev/null 2>&1']
    assert 'docker exec "$EDGE_NAME" nginx -c /etc/team24-edge/nginx.conf -s reload >/dev/null' in lines
    # switch and rollback both go through reload_edge
    assert lines.count("reload_edge") == 1
    assert any(l.endswith("&& reload_edge || true") and "rollback" in l for l in lines)
    for path in ("deploy/watchdog.sh", "docker-compose.yml"):
        with open(os.path.join(REPO, path)) as f:
            assert not [l for l in _code_lines(f.read()) if "docker kill" in l]


def test_edge_restart_policy_is_always_apps_stay_unless_stopped():
    text = _deploy_script()
    lines = _code_lines(text)
    # created --restart no (so edge_up controls the start), raised once it serves
    assert 'docker update --restart always "$EDGE_NAME" >/dev/null' in lines
    assert not [l for l in lines if "unless-stopped" in l and "EDGE_NAME" in l]
    run_container = text.split("run_container() {")[1].split("\n}\n")[0]
    assert "--restart unless-stopped" in run_container
    with open(os.path.join(REPO, "docker-compose.yml")) as f:
        compose = f.read()
    assert compose.split("  edge:")[1].count("restart: always") == 1


def _edge_policy_fixture(fake, policy):
    bindir, root = fake
    _executable(bindir / "docker", f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{root}/calls"
        case "$1" in
            inspect) echo "{policy}" ;;
            update|exec) exit 0 ;;
            *) echo "unexpected docker $*" >&2; exit 99 ;;
        esac
        """)
    text = _deploy_script()
    funcs = "".join("\n".join(text.split(f"{n}() {{")[1].split("\n}\n")[0:1]).join([f"{n}() {{", "\n}\n"])
                    for n in ("reload_edge", "ensure_edge_restart_policy"))
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    return subprocess.run(["bash", "-c", f'EDGE_NAME=edge-x\n{funcs}\nensure_edge_restart_policy\nreload_edge'],
                          env=env, capture_output=True, text=True)


@pytest.mark.parametrize("policy,updated", [("unless-stopped", True), ("no", True), ("always", False)])
def test_existing_edge_is_moved_to_always_and_reloaded_by_exec(fake_docker, policy, updated):
    r = _edge_policy_fixture(fake_docker, policy)
    assert r.returncode == 0, r.stderr
    calls = (fake_docker[1] / "calls").read_text().splitlines()
    assert ("update --restart always edge-x" in calls) is updated
    assert calls[-1] == "exec edge-x nginx -c /etc/team24-edge/nginx.conf -s reload"
    assert not [c for c in calls if c.startswith("kill")]
