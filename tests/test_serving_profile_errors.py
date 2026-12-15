"""Profile API status handling: 404 is an unknown user, 429/5xx are errors."""
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from serving import user_profiles
from serving.user_profiles import FetchTimeout, ProfileAPIError, ProfileStore, http_fetcher


class _Api(BaseHTTPRequestHandler):
    script = []   # Statuses to answer with, in order; the last one repeats.
    headers_extra = {}
    hits = 0

    def do_GET(self):
        cls = type(self)
        status = cls.script[min(cls.hits, len(cls.script) - 1)]
        cls.hits += 1
        raw = None
        if isinstance(status, tuple):   # (status, raw body bytes)
            status, raw = status
        if status == "drip":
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
        body = b""
        if status == 200:
            uid = self.path.rsplit("/", 1)[-1]
            body = json.dumps({"user_id": int(uid), "self_description_likes": "drama"}).encode()
        if raw is not None:
            body = raw
        self.send_response(status)
        for k, v in cls.headers_extra.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def api():
    _Api.script, _Api.headers_extra, _Api.hits = [200], {}, 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Api)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield server
    server.shutdown()
    server.server_close()


def _store(api, **kw):
    kw.setdefault("wait_seconds", 2)
    return ProfileStore(fetcher=http_fetcher(api.url, deadline=kw.pop("deadline", 0.5)), **kw)


def _recent(store):
    return store.stats.snapshot()["recent"]


def test_404_is_not_found_and_cached_for_negative_ttl(api):
    _Api.script = [404]
    store = _store(api, negative_ttl=30, error_ttl=0.05)
    try:
        assert store.get("7") is None
        time.sleep(0.1)  # Longer than error_ttl: still cached.
        assert store.get("7") is None
        assert _Api.hits == 1
        assert _recent(store) == {"ok": 0, "not_found": 1, "error": 0, "timeout": 0}
    finally:
        store.close()


def test_400_user_not_found_is_not_found_and_healthy(api):
    _Api.script = [(400, b'{"message":"user not found"}')]
    store = _store(api, negative_ttl=30, error_ttl=0.05)
    try:
        for uid in range(1, 13):
            assert store.get(str(uid)) is None
        time.sleep(0.1)  # Longer than error_ttl: still cached.
        assert store.get("1") is None
        assert _Api.hits == 12
        snap = store.stats.snapshot()
        assert snap["recent"] == {"ok": 0, "not_found": 12, "error": 0, "timeout": 0}
        assert snap["healthy"] is True
    finally:
        store.close()


@pytest.mark.parametrize("body", [b'{"message":"bad request"}', b"user not found",
                                  b"", b'["user not found"]', b'{"message":null}'])
def test_400_other_body_is_an_error(api, body):
    _Api.script = [(400, body)]
    store = _store(api, negative_ttl=30, error_ttl=0.3)
    try:
        assert store.get("7") is None
        assert _recent(store)["error"] == 1 and _recent(store)["not_found"] == 0
    finally:
        store.close()


@pytest.mark.parametrize("status", [500, 503, 418])   # 429 backs off: test_serving_profile_ratelimit.py
def test_server_errors_are_errors_with_short_cache(api, status):
    _Api.script = [status]
    store = _store(api, negative_ttl=30, error_ttl=0.3)
    try:
        assert store.get("7") is None
        hits = _Api.hits
        assert _recent(store)["error"] == 1 and _recent(store)["not_found"] == 0
        assert store.get("7") is None and _Api.hits == hits  # Cached.
        time.sleep(0.4)
        store.get("7")
        assert _Api.hits > hits  # Expired after error_ttl, far below negative_ttl.
    finally:
        store.close()


def test_503_then_200_retries_once_within_deadline(api):
    _Api.script = [503, 200]
    store = _store(api)
    try:
        assert store.get("7")["self_description_likes"] == "drama"
        assert _Api.hits == 2
        assert _recent(store)["ok"] == 1 and _recent(store)["error"] == 0
    finally:
        store.close()


def test_at_most_one_retry(api):
    _Api.script = [503]
    store = _store(api)
    try:
        store.get("7")
        assert _Api.hits == 2 and _recent(store)["error"] == 1
    finally:
        store.close()


def test_500_is_not_retried(api):
    _Api.script = [500, 200]
    store = _store(api)
    try:
        assert store.get("7") is None
        assert _Api.hits == 1
    finally:
        store.close()


def test_retry_after_longer_than_deadline_means_no_retry(api):
    _Api.script = [429, 200]
    _Api.headers_extra = {"Retry-After": "2"}
    store = _store(api, deadline=0.5)
    try:
        started = time.monotonic()
        assert store.get("7") is None
        assert time.monotonic() - started < 0.5
        assert _Api.hits == 1 and _recent(store)["error"] == 1
    finally:
        store.close()


def test_retry_after_that_fits_is_honoured_for_503(api):
    _Api.script = [503, 200]
    _Api.headers_extra = {"Retry-After": "0.1"}
    fetch = http_fetcher(api.url, deadline=0.6)
    started = time.monotonic()
    assert fetch("7")["user_id"] == "7"
    assert 0.1 <= time.monotonic() - started < 0.6


def test_fetcher_raises_profile_api_error_with_status(api):
    _Api.script = [500]
    with pytest.raises(ProfileAPIError) as info:
        http_fetcher(api.url)("7")
    assert info.value.status == 500


def test_slow_drip_still_times_out_at_deadline(api):
    _Api.script = ["drip"]
    started = time.monotonic()
    with pytest.raises(FetchTimeout):
        http_fetcher(api.url, deadline=0.3)("7")
    assert time.monotonic() - started < 0.6


def test_retry_never_exceeds_deadline(api):
    _Api.script = [503, "drip"]
    started = time.monotonic()
    with pytest.raises(FetchTimeout):
        http_fetcher(api.url, deadline=0.4)("7")
    assert time.monotonic() - started < 0.7


def test_healthy_flips_false_under_5xx_storm(api):
    _Api.script = [200] * 10 + [503]
    store = _store(api, error_ttl=0.01)
    try:
        for uid in range(1, 11):
            store.get(str(uid))
        assert store.stats.snapshot()["healthy"] is True
        for uid in range(100, 140):
            store.get(str(uid))
        snap = store.stats.snapshot()
        assert snap["healthy"] is False and snap["recent"]["not_found"] == 0
    finally:
        store.close()


def test_error_logging_is_rate_limited_and_has_no_user_ids(monkeypatch, caplog):
    clock = [1000.0]
    monkeypatch.setattr(user_profiles.time, "monotonic", lambda: clock[0])
    log = user_profiles.ErrorLog(interval=30)
    with caplog.at_level(logging.WARNING, logger="serving.user_profiles"):
        log.record(503)
        log.record(503)
        log.record(429)
        assert len(caplog.records) == 1
        clock[0] += 31
        log.record(500)
    assert len(caplog.records) == 2
    assert "HTTP 429=1" in caplog.records[0].getMessage() or "HTTP 503=1" in caplog.records[0].getMessage()
    assert "HTTP 500=1" in caplog.records[1].getMessage()
