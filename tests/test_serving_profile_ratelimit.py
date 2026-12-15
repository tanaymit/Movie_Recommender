"""HTTP 429 cooldown, the preloaded SQLite profile store, and the lookup metric."""
import json
import os
import sqlite3

import pytest

from pipeline.profiles_db import build_profiles_db
from serving import metrics
from serving.config import ServingConfig
from serving.user_profiles import Cooldown, ProfileAPIError, ProfileDB, ProfileStore, http_fetcher
from tests.test_serving_profile_errors import _Api, api  # noqa: F401  (api is a fixture)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def profile(uid, likes="drama"):
    return {"user_id": uid, "self_description_likes": likes}


def make_store(fetch, clock=None, **kw):
    kw.setdefault("wait_seconds", 2)
    store = ProfileStore(fetcher=fetch, **kw)
    if clock:
        store.cooldown = Cooldown(clock)
    return store


def lookups():
    return {s: metrics.PROFILE_LOOKUP.labels(s)._value.get() for s in metrics.LOOKUP_SOURCES}


def delta(before):
    after = lookups()
    return {k: after[k] - before[k] for k in after}


# ---- 429 handling ---------------------------------------------------------------------------

def test_429_is_not_retried(api):  # noqa: F811
    _Api.script, _Api.headers_extra = [429, 200], {"Retry-After": "0"}
    with pytest.raises(ProfileAPIError) as info:
        http_fetcher(api.url, deadline=1)("7")
    assert _Api.hits == 1 and info.value.status == 429 and info.value.retry_after == 0


def test_429_opens_cooldown_and_no_api_calls_during_it():
    clock, calls = Clock(), []

    def fetch(uid):
        calls.append(uid)
        raise ProfileAPIError(429)

    store = make_store(fetch, clock)
    try:
        assert store.get("1") is None and calls == ["1"]
        for uid in "2345":
            assert store.get(uid) is None
        assert calls == ["1"]                                  # Cooling down: API untouched.
        assert store.stats.snapshot()["totals"]["busy"] == 4
        clock.now += 1.1                                       # 1 s backoff is over.
        store.get("6")
        assert calls == ["1", "6"]
    finally:
        store.close()


def test_cooldown_still_serves_cached_and_stale_profiles():
    clock = Clock()
    store = make_store(lambda uid: (_ for _ in ()).throw(ProfileAPIError(429)), clock,
                       initial={"5": profile("5")})
    try:
        store.cooldown.trip()
        assert store.get("5")["self_description_likes"] == "drama"
        store.cache["5"] = (0, store.cache["5"][1])            # Expired entry: stale is served.
        assert store.get("5")["user_id"] == "5"
        assert store.get("6") is None
    finally:
        store.close()


def test_retry_after_is_honoured_and_capped():
    clock = Clock()
    cd = Cooldown(clock)
    assert cd.trip(7) == 7 and cd.active()
    clock.now += 6.9
    assert cd.active()
    clock.now += 0.2
    assert not cd.active()
    assert cd.trip(600) == 1.0          # Over 60 s is ignored: exponential backoff instead.


def test_backoff_doubles_to_30s_and_resets_on_success():
    clock = Clock()
    cd = Cooldown(clock)
    assert [cd.trip() for _ in range(7)] == [1, 2, 4, 8, 16, 30, 30]
    cd.reset()
    assert cd.trip() == 1


def test_success_resets_backoff_in_store():
    clock, outcomes = Clock(), [ProfileAPIError(429), ProfileAPIError(429), profile("3")]

    def fetch(uid):
        o = outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o

    store = make_store(fetch, clock)
    try:
        store.get("1")
        clock.now += 1.1
        store.get("2")
        assert store.cooldown.backoff == 2
        clock.now += 2.1
        assert store.get("3")["user_id"] == "3"
        assert store.cooldown.backoff == 0
    finally:
        store.close()


def test_cooldown_is_logged_through_the_rate_limited_warning(caplog):
    store = make_store(lambda uid: (_ for _ in ()).throw(ProfileAPIError(429, 5)))
    try:
        with caplog.at_level("WARNING"):
            store.get("1")
        msg = caplog.records[-1].getMessage()
        assert "HTTP 429=1" in msg and "cooling down 5s" in msg
    finally:
        store.close()


def test_non_429_errors_do_not_open_cooldown():
    store = make_store(lambda uid: (_ for _ in ()).throw(ProfileAPIError(503)))
    try:
        store.get("1")
        assert not store.cooldown.active()
    finally:
        store.close()


# ---- ttl --------------------------------------------------------------------------------------

def test_default_ttl_is_24h_and_configurable():
    assert ProfileStore().ttl == 24 * 3600
    assert ServingConfig.from_env({}).profile_ttl_seconds == 24 * 3600
    assert ServingConfig.from_env({"PROFILE_TTL_SECONDS": "600"}).profile_ttl_seconds == 600


# ---- SQLite store -----------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path):
    users = tmp_path / "users.jsonl"
    rows = [{"user_id": 11, "self_description_likes": "x" * 5000, "self_description_dislikes": "gore"},
            {"user_id": 12, "self_description_likes": "comedy"},
            {"user_id": "bad id"}, {"self_description_likes": "no id"}]
    users.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    out = tmp_path / "profiles.sqlite"
    result = build_profiles_db(str(users), str(out))
    assert result["loaded"] == 2 and result["skipped"] == 3
    return str(out)


def test_build_caps_descriptions_and_uses_schema(db_path):
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT likes, dislikes FROM profiles WHERE user_id='12'").fetchone() == ("comedy", "")
    assert len(conn.execute("SELECT likes FROM profiles WHERE user_id='11'").fetchone()[0]) == 2048
    # age (M4 safety filter) is the newest column; NULL when the record has none.
    assert [r[1] for r in conn.execute("PRAGMA table_info(profiles)")] == ["user_id", "likes", "dislikes", "age"]
    assert conn.execute("SELECT age FROM profiles WHERE user_id='12'").fetchone() == (None,)




def test_db_hit_then_miss_goes_to_api(db_path):
    calls = []

    def fetch(uid):
        calls.append(uid)
        return profile(uid, "api")

    store = make_store(fetch, db_path=db_path)
    before, fetch_before = lookups(), store.stats.snapshot()["totals"]["ok"]
    try:
        assert store.get("12")["self_description_likes"] == "comedy"
        assert calls == []
        assert store.get("99")["self_description_likes"] == "api"
        assert store.get("99")["self_description_likes"] == "api"   # now cached
        assert calls == ["99"]
        assert delta(before) == {"cache": 1, "db": 1, "api": 1, "none": 0}
        assert store.stats.snapshot()["totals"]["ok"] - fetch_before == 1  # DB hits don't touch API stats
    finally:
        store.close()


def test_db_is_served_during_cooldown(db_path):
    store = make_store(lambda uid: None, db_path=db_path)
    try:
        store.cooldown.trip(30)
        assert store.get("12") is not None
        assert store.get("404") is None
    finally:
        store.close()


def test_db_without_api_fetcher(db_path):
    store = ProfileStore(db_path=db_path)
    assert store.get("11")["self_description_dislikes"] == "gore" and store.get("5") is None


def test_missing_or_corrupt_db_falls_back_to_api(tmp_path):
    bad = tmp_path / "bad.sqlite"
    bad.write_bytes(b"not a database" * 100)
    for path in (str(tmp_path / "nope.sqlite"), str(bad)):
        store = make_store(lambda uid: profile(uid, "api"), db_path=path)
        try:
            assert store.get("1")["self_description_likes"] == "api"
        finally:
            store.close()


def test_db_connection_is_reopened_after_fork(db_path):
    db = ProfileDB(db_path)
    assert db.get("12") and db.pid == os.getpid()
    parent_conn = db.conn
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            ok = db.get("12") is not None and db.conn is not parent_conn and db.pid == os.getpid()
            os.write(w, b"1" if ok else b"0")
        finally:
            os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(r, 1) == b"1"
    assert db.get("11")          # Parent unaffected.


def test_config_finds_profiles_db_in_model_dir(tmp_path):
    assert ServingConfig.from_env({"MODEL_DIR": str(tmp_path)}).cold_start_profiles_db == ""
    (tmp_path / "profiles.sqlite").write_bytes(b"")
    assert ServingConfig.from_env({"MODEL_DIR": str(tmp_path)}).cold_start_profiles_db.endswith("profiles.sqlite")
    assert ServingConfig.from_env({"MODEL_DIR": str(tmp_path),
                                   "COLD_START_PROFILES_DB": ""}).cold_start_profiles_db == ""


def test_profile_lookup_series_exist_and_labels_fixed():
    assert metrics.LOOKUP_SOURCES == ("cache", "db", "api", "none")
    assert metrics.FETCH_OUTCOMES == ("ok", "not_found", "timeout", "error", "busy", "wait_timeout")
