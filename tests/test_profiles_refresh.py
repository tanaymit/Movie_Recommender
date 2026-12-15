"""pipeline/profiles_refresh.py: missing IDs, limits, 429, atomic replace, ledger, lock (fake API)."""
import fcntl
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from pipeline import profiles_refresh as pr


class Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}

    def json(self):
        return self._payload


class FakeApi:
    """The course API: unknown IDs fail a whole bulk with 400; optional 429 after N calls."""

    def __init__(self, known, rate_limit_after=None):
        self.known, self.rate_limit_after, self.urls = set(known), rate_limit_after, []

    def get(self, url, timeout=None):
        self.urls.append(url)
        if self.rate_limit_after is not None and len(self.urls) > self.rate_limit_after:
            return Resp(429, headers={"Retry-After": "1"})
        ids = url.rsplit("/", 1)[1].split(",")
        if any(i not in self.known for i in ids):
            return Resp(400, {"message": "user not found"})
        return Resp(200, [{"user_id": int(i), "self_description_likes": f"likes {i}"} for i in ids])


def client(api, **kw):
    return pr.PoliteClient("http://api.test", session=api, sleep=lambda s: None, max_rps=0,
                           retries=2, **kw)


def write_users(path, ids):
    path.write_text("".join(json.dumps({"user_id": i, "self_description_likes": f"old {i}"}) + "\n"
                            for i in ids))


@pytest.fixture
def seeded(tmp_path):
    seed = tmp_path / "seed.jsonl"
    write_users(seed, range(1, 11))
    return tmp_path / "profiles", seed


def logs(*ids):
    return "".join(f"2026-10-27 [INFO] svc: User: {i} | Recs: 20 | Client: x | Latency: 1ms\n"
                   for i in ids) + "noise line\nUser: abc | bad\nUser: 0 | bad\n"


def run(directory, seed, ids, api, **kw):
    kw.setdefault("read_logs", lambda container, since: logs(*ids))
    return pr.refresh(str(directory), bootstrap_from=str(seed), client=client(api), **kw)


def rows(directory):
    return pr.count_rows(str(directory / "profiles.sqlite"))


def test_ids_from_logs_keeps_valid_unique_in_order():
    assert pr.ids_from_logs(logs(5, 3, 5, 9)) == ["5", "3", "9"]


def test_bootstrap_then_fetch_only_missing(seeded):
    directory, seed = seeded
    before = seed.read_bytes()
    api = FakeApi(known={"11", "12", "13"})
    s = run(directory, seed, [3, 11, 12, 13, 5], api)
    assert seed.read_bytes() == before                      # source untouched
    assert (s["ids_seen"], s["missing"], s["fetched"]) == (5, 3, 3)
    assert (s["rows_before"], s["rows_after"], s["stopped_reason"]) == (10, 13, "done")
    assert len(api.urls) == 1 and api.urls[0].endswith("/user/11,12,13")
    assert rows(directory) == 13
    conn = sqlite3.connect(directory / "profiles.sqlite")
    assert conn.execute("SELECT likes FROM profiles WHERE user_id='12'").fetchone() == ("likes 12",)
    assert (directory / "profiles.sqlite.prev").exists()
    assert pr.count_rows(str(directory / "profiles.sqlite.prev")) == 10
    summary = json.loads((directory / "refresh.log").read_text().splitlines()[-1])
    assert summary["fetched"] == 3 and "duration_s" in summary
    assert not [f for f in os.listdir(directory) if ".new-" in f or ".tmp" in f]


def test_nothing_missing_touches_nothing(seeded):
    directory, seed = seeded
    api = FakeApi(known=set())
    run(directory, seed, [1], api)
    inode = os.stat(directory / "profiles.sqlite").st_ino
    s = run(directory, seed, [1, 2, 3], api)
    assert s["missing"] == 0 and api.urls == []
    assert os.stat(directory / "profiles.sqlite").st_ino == inode


def test_unknown_ids_are_split_and_remembered_for_seven_days(seeded):
    directory, seed = seeded
    api = FakeApi(known={"11", "13"})
    s = run(directory, seed, [11, 12, 13], api)
    assert (s["fetched"], s["not_found"]) == (2, 1)
    assert set(json.load(open(directory / "not_found.json"))) == {"12"}
    api.urls.clear()
    s = run(directory, seed, [11, 12, 13], api)
    assert s["missing"] == 0 and api.urls == []             # the fake is not requested again
    # After the TTL it is tried again.
    later = pr.time.time() + pr.NOT_FOUND_TTL + 10
    s = run(directory, seed, [12], api, now=lambda: later)
    assert s["missing"] == 1 and api.urls


def test_stops_on_first_429_and_keeps_what_it_fetched(seeded):
    directory, seed = seeded
    ids = list(range(100, 100 + 450))                       # 3 bulk requests
    api = FakeApi(known={str(i) for i in ids}, rate_limit_after=1)
    s = run(directory, seed, ids, api)
    assert s["stopped_reason"] == "429" and s["fetched"] == 200
    assert len(api.urls) == 2                               # no retry storm after the 429
    assert s["rows_after"] == 210 == rows(directory)


def test_request_budget(seeded):
    directory, seed = seeded
    ids = list(range(100, 100 + 450))
    api = FakeApi(known={str(i) for i in ids})
    s = run(directory, seed, ids, api, max_requests=2)
    assert s["stopped_reason"] == "budget" and len(api.urls) == 2 and s["fetched"] == 400


def test_runtime_limit(seeded):
    directory, seed = seeded
    ids = list(range(100, 100 + 450))
    ticks = iter(range(0, 10000, 100))
    api = FakeApi(known={str(i) for i in ids})
    s = run(directory, seed, ids, api, max_seconds=250, clock=lambda: next(ticks))
    assert s["stopped_reason"] == "runtime" and 0 < s["fetched"] < 450


def test_pacing_between_requests(seeded):
    directory, seed = seeded
    sleeps, now = [], [0.0]
    api = FakeApi(known={str(i) for i in range(100, 500)})
    c = pr.PoliteClient("http://api.test", session=api, max_rps=2, clock=lambda: now[0],
                        sleep=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)))
    c.request("user", ["100"])
    c.request("user", ["101"])
    assert sleeps == [pytest.approx(0.5)]


def test_failed_sanity_check_leaves_live_db_untouched(seeded, monkeypatch):
    directory, seed = seeded
    api = FakeApi(known={"11"})
    run(directory, seed, [1], api)
    before = (directory / "profiles.sqlite").read_bytes()
    ino = os.stat(directory / "profiles.sqlite").st_ino

    def shrunk(users, out):                                 # a broken build: no rows at all
        conn = sqlite3.connect(out)
        conn.execute("CREATE TABLE profiles (user_id TEXT PRIMARY KEY, likes TEXT, dislikes TEXT)")
        conn.commit()
        conn.close()

    monkeypatch.setattr(pr, "build_profiles_db", shrunk)
    with pytest.raises(pr.RefreshFailed):
        run(directory, seed, [11], api)
    assert (directory / "profiles.sqlite").read_bytes() == before
    assert os.stat(directory / "profiles.sqlite").st_ino == ino
    assert not [f for f in os.listdir(directory) if ".new-" in f]
    assert "RefreshFailed" in (directory / "refresh.log").read_text().splitlines()[-1]


def test_rebuild_is_an_atomic_rename_so_open_readers_keep_the_old_file(seeded):
    directory, seed = seeded
    run(directory, seed, [], FakeApi(set()))
    old = sqlite3.connect(f"file:{directory}/profiles.sqlite?mode=ro&immutable=1", uri=True)
    run(directory, seed, [11], FakeApi({"11"}))
    assert old.execute("SELECT COUNT(*) FROM profiles").fetchone()[0] == 10   # old inode, intact
    assert rows(directory) == 11


def test_second_run_is_refused_while_the_lock_is_held(seeded):
    directory, seed = seeded
    directory.mkdir()
    with open(directory / ".refresh.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit) as exc:
            run(directory, seed, [11], FakeApi({"11"}))
    assert exc.value.code == pr.EXIT_LOCKED
    assert not (directory / "profiles.sqlite").exists()


def test_without_store_or_bootstrap_it_fails(tmp_path):
    with pytest.raises(pr.RefreshFailed):
        pr.refresh(str(tmp_path / "p"), read_logs=lambda c, s: "")


def test_dry_run_writes_nothing(seeded):
    directory, seed = seeded
    run(directory, seed, [], FakeApi(set()))
    api = FakeApi({"11"})
    s = run(directory, seed, [11], api, dry_run=True)
    assert s["missing"] == 1 and api.urls == [] and rows(directory) == 10


def test_cli_is_registered_and_exits_nonzero_on_failure(tmp_path):
    out = subprocess.run([sys.executable, "-m", "pipeline", "profiles-refresh", "--dir", str(tmp_path / "x"),
                          "--container", ""], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 1 and "--bootstrap-from" in out.stderr
