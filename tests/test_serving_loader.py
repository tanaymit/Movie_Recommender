"""Tests for serving config, model loading and the profile store (no network)."""
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import pytest

from models.cold_start import ColdStartRecommender
from serving import model_loader
from serving.config import DEFAULT_API_URL, ServingConfig
from serving.model_loader import (BASELINE_RECOMMENDATIONS, Recommender, artifact_version,
                                  backfill, load_cold_start, load_recommender)
from serving.user_profiles import FetchTimeout, ProfileStore, clean_profile, http_fetcher


# ------------------------------------------------------------------ config

def test_config_defaults():
    config = ServingConfig.from_env({})
    assert config.rec_model == "b"
    assert config.port == 8082 and config.host == "0.0.0.0"
    assert config.api_url == DEFAULT_API_URL
    assert config.model_dir.endswith("data/models")
    assert config.cold_start_model_path.endswith("data/models/cold_start.pkl")
    assert config.cold_start_users_path.endswith("data/raw/users.jsonl")
    assert config.cold_start_api_url == DEFAULT_API_URL


def test_config_overrides_and_explicit_empty_disables():
    config = ServingConfig.from_env({
        "TEAM24_DATA_DIR": "/srv/data", "TEAM24_API_URL": "http://api:1/", "PORT": "9000",
        "REC_MODEL": " A ", "COLD_START_API_URL": "", "MODEL_VERSION": "2026-10-21"})
    assert config.model_dir == "/srv/data/models"
    assert config.cold_start_model_path == "/srv/data/models/cold_start.pkl"
    assert config.api_url == "http://api:1"
    assert config.port == 9000 and config.rec_model == "a"
    assert config.cold_start_api_url == "" and config.model_version == "2026-10-21"


def test_config_model_dir_drives_cold_start_default():
    config = ServingConfig.from_env({"MODEL_DIR": "/models"})
    assert config.cold_start_model_path == "/models/cold_start.pkl"


# ---------------------------------------------------------------- backfill

def test_backfill_dedupes_caps_and_tops_up():
    out = backfill(["a", "a", BASELINE_RECOMMENDATIONS[0], "b"], 20)
    assert out[:3] == ["a", BASELINE_RECOMMENDATIONS[0], "b"]
    assert len(out) == 20 and len(set(out)) == 20
    assert backfill([str(i) for i in range(50)], 20) == [str(i) for i in range(20)]
    assert backfill(None, 3) == BASELINE_RECOMMENDATIONS[:3]


def test_recommend_nonpositive_k_and_no_cold_model():
    rec = Recommender()
    assert rec.recommend("1", k=0) == []
    assert rec.recommend("1") == BASELINE_RECOMMENDATIONS[:20]
    assert rec.popular(5) == BASELINE_RECOMMENDATIONS[:5]


def test_is_cold_uses_has_user_and_unknown_shapes():
    class HasUser:
        def has_user(self, uid):
            return uid == "1"
    assert not Recommender(HasUser()).is_cold("1")
    assert Recommender(HasUser()).is_cold("2")
    assert not Recommender(object()).is_cold("2")  # No membership info: treat as warm.


def test_cold_model_failure_falls_back():
    class Bad:
        def recommend(self, profile=None, n=20):
            raise ValueError("bad profile")
    assert Recommender(cold_model=Bad()).recommend("5") == BASELINE_RECOMMENDATIONS[:20]


def test_close_closes_profile_store():
    profiles = MagicMock()
    Recommender(profiles=profiles).close()
    profiles.close.assert_called_once()


# ---------------------------------------------------------------- versions

def test_artifact_version_prefers_version_file(tmp_path):
    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"weights")
    hashed = artifact_version(str(artifact), str(tmp_path))
    assert hashed.startswith("sha256:") and len(hashed) == 19
    (tmp_path / "VERSION").write_text("20261021-abc123\nignored\n")
    assert artifact_version(str(artifact), str(tmp_path)) == "20261021-abc123"
    assert artifact_version(str(tmp_path / "missing.pkl")) == "none"


# ----------------------------------------------------------------- loading

def tiny_cold_model():
    movies = [dict(id=f"m{i}", title=f"Movie Number {i}", genres=[{"name": "Comedy"}],
                   overview="funny") for i in range(8)]
    return ColdStartRecommender(weight=1).fit(movies, {f"m{i}": 8 - i for i in range(8)})


def config_for(tmp_path, **kw):
    base = dict(rec_model="pop", model_dir=str(tmp_path), cold_start_model_path="",
                cold_start_users_path="", cold_start_api_url="")
    base.update(kw)
    return ServingConfig(**base)


def test_load_cold_start_disabled_missing_and_corrupt(tmp_path):
    assert load_cold_start(config_for(tmp_path)) == (None, None, None, None)
    missing = config_for(tmp_path, cold_start_model_path=str(tmp_path / "nope.pkl"))
    assert load_cold_start(missing) == (None, None, None, None)
    required = config_for(tmp_path, cold_start_model_path=str(tmp_path / "nope.pkl"),
                          cold_start_required=True)
    assert "not found" in load_cold_start(required)[2]
    corrupt = tmp_path / "bad.pkl"
    corrupt.write_bytes(b"not a pickle")
    cold, profiles, error, _ = load_cold_start(config_for(tmp_path, cold_start_model_path=str(corrupt)))
    assert cold is None and profiles is None and "failed to load" in error


def test_broken_cold_start_artifact_makes_health_degraded(tmp_path):
    corrupt = tmp_path / "cold_start.pkl"
    corrupt.write_bytes(b"not a pickle")
    info = load_recommender(config_for(tmp_path, cold_start_model_path=str(corrupt))).info()
    assert info["status"] == "degraded"
    assert info["cold_start"]["enabled"] is False and "cold start" in info["error"]


def test_bad_users_lines_are_skipped_counted_and_capped(tmp_path):
    path = tmp_path / "cold_start.pkl"
    tiny_cold_model().save(path)
    users = tmp_path / "users.jsonl"
    users.write_bytes("\n".join([
        json.dumps({"user_id": 5, "self_description_likes": "x" * 10000}),
        "{not json", "[1, 2]", json.dumps({"no_id": 1}), "", "\x00garbage",
        json.dumps({"data": {"user_id": 6, "self_description_likes": "comedy"}}),
    ]).encode() + b"\n\xff\xfe not utf-8\n")
    rec = load_recommender(config_for(tmp_path, cold_start_model_path=str(path),
                                      cold_start_users_path=str(users)))
    try:
        info = rec.info()
        assert info["status"] == "ok" and info["cold_start"]["enabled"]
        assert info["cold_start"]["profile_cache"] == {"loaded": 2, "bad_lines": 5}
        assert len(rec.profiles.get("5")["self_description_likes"]) == 2048
    finally:
        rec.close()


def test_health_reads_bundle_version_and_metadata(tmp_path, monkeypatch):
    (tmp_path / "model_b_content.pkl").write_bytes(b"x")
    (tmp_path / "VERSION").write_text("20261021T120000Z\n")
    (tmp_path / "metadata.json").write_text(json.dumps({
        "version": "20261021T120000Z", "model": "b", "trained_at": "2026-10-21T12:00:00+00:00",
        "git_commit": "abc", "data": {"nested": "dropped"}}))

    class Model:
        user2idx = {}
        def recommend(self, uid, n=20):
            return []
    monkeypatch.setitem(model_loader.LOADERS, "b",
                        lambda d: (Model(), "Fake B", str(tmp_path / "model_b_content.pkl")))
    info = load_recommender(config_for(tmp_path, rec_model="b")).info()
    assert info["model_version"] == "20261021T120000Z"
    assert info["metadata"] == {"version": "20261021T120000Z", "model": "b",
                                "trained_at": "2026-10-21T12:00:00+00:00", "git_commit": "abc"}
    (tmp_path / "metadata.json").write_text("[]")
    assert model_loader.read_metadata(str(tmp_path)) is None
    (tmp_path / "metadata.json").write_text("{broken")
    assert model_loader.read_metadata(str(tmp_path)) is None


def test_load_recommender_with_cold_start_backfills_small_catalog(tmp_path):
    path = tmp_path / "cold_start.pkl"
    tiny_cold_model().save(path)
    users = tmp_path / "users.jsonl"
    users.write_text(json.dumps({"user_id": 5, "self_description_likes": "comedy"}) + "\n")
    rec = load_recommender(config_for(tmp_path, cold_start_model_path=str(path),
                                      cold_start_users_path=str(users),
                                      cold_start_api_url="http://127.0.0.1:9"))
    try:
        info = rec.info()
        assert info["model"] == "popularity baseline + shared cold start"
        assert info["cold_start"]["enabled"] and info["cold_start"]["online_profiles"]
        assert info["cold_start"]["version"].startswith("sha256:")
        out = rec.recommend("5")
        assert len(out) == 20 and len(set(out)) == 20 and out[:8] == [f"m{i}" for i in range(8)]
    finally:
        rec.close()


def test_load_recommender_uses_loader_and_version(tmp_path, monkeypatch):
    artifact = tmp_path / "fake.pkl"
    artifact.write_bytes(b"x")

    class Model:
        user2idx = {"1": 0}
        def recommend(self, uid, n=20):
            return ["only-one"]

    monkeypatch.setitem(model_loader.LOADERS, "b", lambda d: (Model(), "Fake B", str(artifact)))
    rec = load_recommender(config_for(tmp_path, rec_model="b", model_version="v7"))
    assert rec.info()["model_version"] == "v7" and rec.info()["artifact"] == "fake.pkl"
    out = rec.recommend("1")
    assert out[0] == "only-one" and len(out) == 20


def test_load_recommender_failures_degrade_to_popularity(tmp_path):
    # Real Model B loader against an empty directory: file not found.
    rec = load_recommender(config_for(tmp_path, rec_model="b"))
    assert rec.model is None and rec.info()["status"] == "degraded"
    rec = load_recommender(config_for(tmp_path, rec_model="zzz"))
    assert "unknown REC_MODEL" in rec.info()["error"]
    rec = load_recommender(config_for(tmp_path, rec_model="pop"))
    assert rec.info()["status"] == "ok"


# ---------------------------------------------------------- profile store

def test_clean_profile_rejects_mismatched_ids():
    assert clean_profile("1", {"user_id": 2}) is None
    assert clean_profile("1", "nope") is None
    assert clean_profile("1", {"user_id": 1, "self_description_likes": "x"})["self_description_likes"] == "x"


def test_profile_store_fetches_once_and_caches():
    calls = []

    def fetch(uid):
        calls.append(uid)
        return {"user_id": uid, "self_description_likes": "drama"}
    store = ProfileStore(fetcher=fetch, wait_seconds=1)
    try:
        assert store.get("42")["self_description_likes"] == "drama"
        assert store.get("42")["self_description_likes"] == "drama"
        assert calls == ["42"]
        assert store.get("not-numeric") is None
    finally:
        store.close()
    assert store.get("43") is None  # Closed store never fetches.


def test_profile_store_rejects_bad_limits():
    with pytest.raises(ValueError):
        ProfileStore(maxsize=0)


def test_profile_store_records_fetch_outcomes():
    def fetch(uid):
        if uid == "1":
            return {"user_id": "1", "self_description_likes": "x"}
        if uid == "2":
            return None
        if uid == "3":
            raise FetchTimeout(uid)
        raise OSError("refused")
    store = ProfileStore(fetcher=fetch, wait_seconds=1)
    try:
        for uid in "1234":
            store.get(uid)
        snap = store.stats.snapshot()
        assert snap["recent"] == {"ok": 1, "not_found": 1, "error": 1, "timeout": 1}
        assert snap["healthy"] is None  # Too few samples to judge.
        assert snap["last_ok_at"] and snap["last_failure_at"]
        for uid in range(10, 30):
            store.get(str(uid))
        assert store.stats.snapshot()["healthy"] is False
    finally:
        store.close()


def test_health_exposes_profile_api_stats():
    store = ProfileStore(fetcher=lambda uid: None, wait_seconds=1)
    try:
        store.get("9")
        rec = Recommender(cold_model=object(), profiles=store, online_profiles=True)
        api = rec.info()["cold_start"]["profile_api"]
        assert api["recent"]["not_found"] == 1 and api["window"] == 1
    finally:
        store.close()


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_profile_store_is_lazy_and_fork_safe():
    """preload_app: the master builds the store, workers fork; no threads before fork."""
    before = threading.active_count()
    store = ProfileStore(fetcher=lambda uid: {"user_id": uid, "self_description_likes": "drama"},
                         wait_seconds=2)
    assert store.executor is None and threading.active_count() == before
    pid = os.fork()
    if pid == 0:  # Child: a worker must be able to fetch with its own pool.
        ok = store.get("42") is not None and store.pid == os.getpid()
        os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    store.close()


def test_profile_store_wait_timeout_counted():
    gate = threading.Event()
    store = ProfileStore(fetcher=lambda uid: gate.wait(2) and None, wait_seconds=0.01)
    try:
        assert store.get("5") is None
        assert store.stats.totals["wait_timeout"] == 1
    finally:
        gate.set()
        store.close()


# ------------------------------------------------- HTTP fetcher (local server)

class _Handler(BaseHTTPRequestHandler):
    mode = "ok"

    def do_GET(self):
        uid = self.path.rsplit("/", 1)[-1]
        if self.mode == "drip":
            # Valid headers, then one byte every 100 ms: no single read times out.
            self.send_response(200)
            self.send_header("Content-Length", "100000")
            self.end_headers()
            try:
                for _ in range(100):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass
            return
        if self.mode == "big":
            body = b"[" + b" " * 70000 + b"]"
        elif self.mode == "404":
            self.send_response(404)
            self.end_headers()
            return
        else:
            body = json.dumps({"user_id": int(uid), "self_description_likes": "x" * 5000}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _url(server, path=""):
    return f"http://127.0.0.1:{server.server_address[1]}{path}"


def test_http_fetcher_parses_caps_and_rejects(api):
    _Handler.mode = "ok"
    fetch = http_fetcher(_url(api, "/"))
    profile = fetch("9")
    assert profile["user_id"] == "9" and len(profile["self_description_likes"]) == 2048
    assert fetch("abc") is None and fetch("1" * 21) is None
    _Handler.mode = "404"
    assert fetch("9") is None
    _Handler.mode = "big"
    assert fetch("9") is None


def test_http_fetcher_enforces_wall_clock_deadline_on_drip(api):
    _Handler.mode = "drip"
    fetch = http_fetcher(_url(api), deadline=0.3)
    started = time.monotonic()
    with pytest.raises(FetchTimeout):
        fetch("9")
    assert time.monotonic() - started < 0.6


def test_http_fetcher_connection_refused_and_bad_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(OSError):
        http_fetcher(f"http://127.0.0.1:{port}")("9")
    with pytest.raises(ValueError):
        http_fetcher("ftp://example")
