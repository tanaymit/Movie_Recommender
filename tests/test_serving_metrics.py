"""Prometheus metrics of the inference service (serving/metrics.py, GET /metrics)."""
import importlib.util
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest
from prometheus_client import REGISTRY
from prometheus_client.parser import text_string_to_metric_families

from serving import metrics
from serving.app import create_app
from serving.model_loader import Recommender
from serving.user_profiles import FetchTimeout, ProfileStore
from tests.test_serving_app import CONFIG, Exploding, FakeColdModel, FakeModel, FakeProfiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = {"REMOTE_ADDR": "127.0.0.1"}


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def requests_by_route():
    return {r: value("team24_requests_total", route=r) for r in metrics.ROUTES}


def delta(before, after):
    return {k: after[k] - before[k] for k in before if after[k] != before[k]}


@pytest.fixture
def client():
    profiles = FakeProfiles({"777": {"user_id": "777", "self_description_likes": "scifi"}})
    rec = Recommender(FakeModel(), "Fake", cold_model=FakeColdModel(), profiles=profiles,
                      version="v1", online_profiles=True)
    return create_app(recommender=rec, config=CONFIG).test_client()


@pytest.mark.parametrize("path,route", [
    ("/recommend/1", "known"),
    ("/recommend/777", "cold_start"),
    ("/recommend/888", "cold_start_popular"),
    ("/recommend/abc", "invalid"),
    ("/recommend/1%0A", "invalid"),       # rejected by the router: catch-all handler
    ("/recommend", "invalid"),
])
def test_each_route_is_counted_once(client, path, route):
    before = requests_by_route()
    latency = value("team24_request_latency_seconds_count", route=route)
    lengths = value("team24_recommendation_list_length_count")
    assert client.get(path).status_code == 200
    assert delta(before, requests_by_route()) == {route: 1}
    assert value("team24_request_latency_seconds_count", route=route) == latency + 1
    assert value("team24_recommendation_list_length_count") == lengths + 1


def test_model_exception_counts_as_error():
    client = create_app(recommender=Recommender(Exploding(), "Boom"), config=CONFIG).test_client()
    before = requests_by_route()
    assert client.get("/recommend/1").status_code == 200
    assert delta(before, requests_by_route()) == {"error": 1}


def test_exception_in_app_counts_as_error():
    class Broken(Recommender):
        def recommend_with_route(self, user_id, k=20):
            raise RuntimeError("bypassed the loader's guard")
    client = create_app(recommender=Broken(), config=CONFIG).test_client()
    before = requests_by_route()
    assert client.get("/recommend/1").status_code == 200
    assert delta(before, requests_by_route()) == {"error": 1}


def test_histograms_record_latency_and_list_length(client):
    full = value("team24_recommendation_list_length_bucket", le="20.0")
    short = value("team24_recommendation_list_length_bucket", le="19.0")
    total = value("team24_request_latency_seconds_sum", route="known")
    within_2s = value("team24_request_latency_seconds_bucket", route="known", le="2.0")
    client.get("/recommend/1")
    assert value("team24_recommendation_list_length_bucket", le="20.0") == full + 1
    assert value("team24_recommendation_list_length_bucket", le="19.0") == short  # 20 items
    assert value("team24_request_latency_seconds_sum", route="known") > total
    assert value("team24_request_latency_seconds_bucket", route="known", le="2.0") == within_2s + 1


def test_buckets_match_the_contract():
    assert metrics.LATENCY_BUCKETS == (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2,
                                       0.3, 0.4, 0.5, 0.6, 1, 2)
    assert metrics.LENGTH_BUCKETS == (0, 1, 5, 10, 15, 19, 20)


@pytest.mark.parametrize("addr", ["127.0.0.1", "172.17.0.1", "10.1.2.3", "192.168.5.6",
                                  "172.31.255.1", "::1", "::ffff:127.0.0.1"])
def test_metrics_served_to_loopback_and_private(client, addr):
    response = client.get("/metrics", environ_base={"REMOTE_ADDR": addr})
    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    assert "team24_requests_total" in response.get_data(as_text=True)


@pytest.mark.parametrize("addr", ["128.2.220.123", "8.8.8.8", "172.32.0.1", "2001:db8::1",
                                  "", "not-an-ip"])
def test_metrics_hidden_from_public_addresses(client, addr):
    response = client.get("/metrics", environ_base={"REMOTE_ADDR": addr})
    assert response.status_code == 404
    assert "team24" not in response.get_data(as_text=True)


def test_scrapes_and_health_are_not_counted(client):
    before = requests_by_route()
    lengths = value("team24_recommendation_list_length_count")
    for _ in range(3):
        client.get("/metrics", environ_base=LOCAL)
        client.get("/metrics", environ_base={"REMOTE_ADDR": "8.8.8.8"})
        client.get("/health")
    assert requests_by_route() == before
    assert value("team24_recommendation_list_length_count") == lengths


def test_all_series_exist_before_traffic(client):
    text = client.get("/metrics", environ_base=LOCAL).get_data(as_text=True)
    for route in metrics.ROUTES:
        assert f'team24_requests_total{{route="{route}"}}' in text
    for outcome in metrics.FETCH_OUTCOMES:
        assert f'team24_profile_fetch_total{{outcome="{outcome}"}}' in text


def test_model_info_and_loaded_timestamp():
    rec = Recommender(FakeModel(), "Fake", version="v7", cold_model=FakeColdModel(),
                      cold_start_version="sha256:abc", loaded_at="2026-10-22T02:42:34+00:00")
    create_app(recommender=rec, config=CONFIG)
    assert value("team24_model_info", model="Fake + shared cold start", model_version="v7",
                 cold_start_version="sha256:abc") == 1
    assert value("team24_model_loaded_timestamp_seconds") == 1792636954.0
    assert value("team24_model_info", model="Fake + shared cold start", model_version="v1",
                 cold_start_version="none") == 0  # earlier apps' series are replaced


def test_profile_fetch_outcomes_counted_and_health_stats_kept():
    answers = {"1": {"user_id": "1", "self_description_likes": "x"}, "2": None}

    def fetch(uid):
        if uid == "3":
            raise FetchTimeout(uid)
        if uid == "4":
            raise ValueError("bad json")
        return answers[uid]

    store = ProfileStore(fetcher=fetch, wait_seconds=2)
    before = {o: value("team24_profile_fetch_total", outcome=o) for o in metrics.FETCH_OUTCOMES}
    for uid in "1234":
        store.get(uid)
    deadline = time.monotonic() + 2
    while store.stats.snapshot()["window"] < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    after = {o: value("team24_profile_fetch_total", outcome=o) for o in metrics.FETCH_OUTCOMES}
    assert delta(before, after) == {"ok": 1, "not_found": 1, "timeout": 1, "error": 1}
    snap = store.stats.snapshot()
    assert snap["recent"] == {"ok": 1, "not_found": 1, "error": 1, "timeout": 1}
    store.close()


def test_recording_never_breaks_a_response(client, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("tmpfs full")
    monkeypatch.setattr(metrics.REQUESTS, "labels", boom)
    assert client.get("/recommend/1").status_code == 200


# ------------------------------------------------- gunicorn multiprocess mode

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.read().decode()


def workers_of(master):
    with open(f"/proc/{master}/task/{master}/children") as f:
        return sorted(int(p) for p in f.read().split())


def wait_for(predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            result = predicate()
            if result:
                return result
        except OSError:
            pass
        time.sleep(0.05)
    raise AssertionError("timed out")


def scrape(base):
    status, text = get(base + "/metrics")
    assert status == 200
    samples = {}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            samples[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return samples


def route_count(samples, route):
    return samples.get(("team24_requests_total", (("route", route),)), 0)


@pytest.mark.skipif(importlib.util.find_spec("gunicorn") is None, reason="gunicorn is not installed")
@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="needs /proc")
def test_gunicorn_workers_are_aggregated(tmp_path):
    mpdir = tmp_path / "prom"
    mpdir.mkdir()
    (mpdir / "counter_1.db").write_bytes(b"left over from a previous run")  # wiped at start
    port = free_port()
    env = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=str(mpdir), PORT=str(port),
               REC_MODEL="pop", MODEL_DIR=str(tmp_path), COLD_START_MODEL_PATH="",
               COLD_START_API_URL="", WEB_CONCURRENCY="2", GUNICORN_THREADS="2",
               PYTHONPATH=ROOT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "gunicorn", "-c", "deploy/gunicorn.conf.py",
         "--bind", f"127.0.0.1:{port}", "--worker-tmp-dir", str(tmp_path),
         "serving.app:create_app()"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_for(lambda: get(base + "/health")[0] == 200)
        wait_for(lambda: len(workers_of(proc.pid)) == 2)
        assert not (mpdir / "counter_1.db").exists()

        for i in range(30):
            get(f"{base}/recommend/{1000 + i}")
        for _ in range(10):
            get(f"{base}/recommend/abc")

        # Kill a worker that served requests: its counts must survive in the
        # totals, and its replacement adds to them.
        old = workers_of(proc.pid)
        victim = next(pid for pid in old if (mpdir / f"counter_{pid}.db").exists())
        os.kill(victim, signal.SIGKILL)
        wait_for(lambda: len(set(workers_of(proc.pid)) - set(old)) == 1)
        for i in range(15):
            get(f"{base}/recommend/{2000 + i}")

        samples = scrape(base)
        assert route_count(samples, "cold_start_popular") == 45
        assert route_count(samples, "invalid") == 10
        assert route_count(samples, "known") == 0
        assert samples[("team24_recommendation_list_length_count", ())] == 55
        assert samples[("team24_request_latency_seconds_count",
                        (("route", "cold_start_popular"),))] == 45
        info = [v for (name, _), v in samples.items() if name == "team24_model_info"]
        assert info == [1.0]  # one series, no pid label
        assert samples[("team24_model_loaded_timestamp_seconds", ())] > 1.7e9
        # Values came from more than one process: the killed worker's counts
        # were folded into the archive file by child_exit (so the directory
        # doesn't grow with dead workers), the replacement has its own file.
        pids = {name[len("counter_"):-3] for name in os.listdir(mpdir) if name.startswith("counter_")}
        assert str(victim) not in pids and "archive" in pids and len(pids) >= 2
        # The dead worker's live gauges were dropped by child_exit.
        assert not (mpdir / f"gauge_livemax_{victim}.db").exists()
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
