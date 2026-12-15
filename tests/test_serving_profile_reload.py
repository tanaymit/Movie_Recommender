"""ProfileDB picks up a replaced file without a restart, and polls rarely."""
import json
import os
import sqlite3
import threading
import time

import pytest

from pipeline.profiles_db import build_profiles_db
from serving import metrics
from serving.user_profiles import ProfileDB, ProfileStore


def build(tmp_path, name, users, target="profiles.sqlite"):
    src = tmp_path / f"{name}.jsonl"
    src.write_text("\n".join(json.dumps({"user_id": u, "self_description_likes": f"{name}-{u}"})
                             for u in users) + "\n")
    tmp = tmp_path / f"{name}.sqlite"
    build_profiles_db(str(src), str(tmp))
    return tmp


def replace(tmp_path, name, users):
    """What the refresher does: build elsewhere, rename over the live file."""
    new = build(tmp_path, name, users)
    os.replace(new, tmp_path / "profiles.sqlite")


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


class CountingStat:
    def __init__(self):
        self.calls = 0

    def __call__(self, path):
        self.calls += 1
        return os.stat(path)


@pytest.fixture
def live(tmp_path):
    replace(tmp_path, "v1", [1, 2])
    clock, stat = Clock(), CountingStat()
    return tmp_path, ProfileDB(str(tmp_path / "profiles.sqlite"), clock=clock, stat=stat), clock, stat


def test_picks_up_a_replaced_file(live):
    tmp_path, db, clock, _ = live
    assert db.get("1")["self_description_likes"] == "v1-1" and db.get("3") is None
    replace(tmp_path, "v2", [1, 2, 3])
    assert db.get("3") is None            # not yet: the 60 s have not passed
    clock.now += 61
    assert db.get("3")["self_description_likes"] == "v2-3"
    assert db.get("1")["self_description_likes"] == "v2-1"
    assert db.rows == 3


def test_stats_at_most_once_per_interval(live):
    _, db, clock, stat = live
    for _ in range(50):
        db.get("1")
    assert stat.calls == 1
    clock.now += 59
    db.get("1")
    assert stat.calls == 1
    clock.now += 2
    db.get("1")
    db.info()
    assert stat.calls == 2


def test_unchanged_file_is_not_reopened(live):
    _, db, clock, _ = live
    db.get("1")
    conn = db.conn
    clock.now += 61
    db.get("1")
    assert db.conn is conn


def test_old_connection_serves_through_the_swap(live):
    """An open handle keeps the old inode: lookups before/during the swap still work."""
    tmp_path, db, clock, _ = live
    db.get("1")
    old = db.conn
    replace(tmp_path, "v2", [1, 2, 3])
    assert old.execute("SELECT likes FROM profiles WHERE user_id='1'").fetchone() == ("v1-1",)
    errors, stop = [], threading.Event()

    def hammer():
        while not stop.is_set():
            if db.get("1") is None or db.get("2") is None:
                errors.append("miss")

    threads = [threading.Thread(target=hammer) for _ in range(4)]
    for t in threads:
        t.start()
    try:
        clock.now += 61
        deadline = time.time() + 5   # Another thread may be doing the swap: old file meanwhile.
        while db.get("3") is None and time.time() < deadline:
            time.sleep(0.01)
        assert db.get("3") is not None
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert not errors


def test_bad_new_file_keeps_the_old_one(live):
    tmp_path, db, clock, _ = live
    db.get("1")
    bad = tmp_path / "bad"
    bad.write_bytes(b"not a database" * 100)
    os.replace(bad, tmp_path / "profiles.sqlite")
    clock.now += 61
    assert db.get("1")["self_description_likes"] == "v1-1"
    clock.now += 61                        # unchanged bad file: not retried
    assert db.get("2") is not None
    replace(tmp_path, "v3", [1, 2, 3, 4])
    clock.now += 61
    assert db.get("4")["self_description_likes"] == "v3-4"


def test_file_appearing_later_is_picked_up(tmp_path):
    clock = Clock()
    db = ProfileDB(str(tmp_path / "profiles.sqlite"), clock=clock)
    assert db.get("1") is None
    replace(tmp_path, "v1", [1])
    clock.now += 61
    assert db.get("1")["self_description_likes"] == "v1-1"


def test_file_removed_keeps_serving(live):
    tmp_path, db, clock, _ = live
    db.get("1")
    os.remove(tmp_path / "profiles.sqlite")
    clock.now += 61
    assert db.get("1") is not None


def test_info_and_gauges(live):
    tmp_path, db, _, _ = live
    info = db.info()
    assert info["rows"] == 2 and info["loaded"] and info["path"].endswith("profiles.sqlite")
    assert 0 <= info["age_seconds"] < 120
    assert metrics.PROFILE_DB_ROWS._value.get() == 2
    assert abs(metrics.PROFILE_DB_MTIME._value.get() - os.path.getmtime(tmp_path / "profiles.sqlite")) < 1


def test_reopens_in_a_forked_child_and_reloads_there(live):
    tmp_path, db, clock, _ = live
    db.get("1")
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            ok = db.get("1") is not None and db.get("3") is None
            replace(tmp_path, "v2", [1, 2, 3])
            db.next_check = 0
            ok = ok and db.get("3") is not None
            os.write(w, b"1" if ok else b"0")
        finally:
            os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(r, 1) == b"1"


def test_store_exposes_db_info(live):
    tmp_path, db, _, _ = live
    store = ProfileStore(db_path=str(tmp_path / "profiles.sqlite"))
    try:
        assert store.get("1")["self_description_likes"] == "v1-1"
        assert store.db_info()["rows"] == 2
    finally:
        store.close()
    assert ProfileStore().db_info() is None
