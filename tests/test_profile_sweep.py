"""pipeline/profile_sweep.py and its place in profiles-refresh: cursor, wrap, skips, stops, batching (fake API)."""
import json
import os

import pytest

from pipeline import profile_sweep as ps
from pipeline import profiles_refresh as pr


class Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}

    def json(self):
        return self._payload


class FakeApi:
    """Ids in `known` exist; a bulk with any other id fails whole with 400."""

    def __init__(self, known, rate_limit_after=None):
        self.known, self.rate_limit_after, self.calls = set(map(str, known)), rate_limit_after, []

    def get(self, url, timeout=None):
        ids = url.rsplit("/", 1)[1].split(",")
        self.calls.append(ids)
        if self.rate_limit_after is not None and len(self.calls) > self.rate_limit_after:
            return Resp(429, headers={"Retry-After": "1"})
        if any(i not in self.known for i in ids):
            return Resp(400, {"message": "user not found"})
        return Resp(200, [{"user_id": int(i), "self_description_likes": f"likes {i}"} for i in ids])


def client(api):
    return pr.PoliteClient("http://api.test", session=api, sleep=lambda s: None, max_rps=0, retries=2)


def write_users(path, ids):
    path.write_text("".join(json.dumps({"user_id": i, "self_description_likes": f"old {i}"}) + "\n"
                            for i in ids))


@pytest.fixture
def prof(tmp_path):
    d = tmp_path / "profiles"
    d.mkdir()
    return d


def state(d):
    return json.loads((d / "sweep_state.json").read_text())


def run_sweep(d, api, have=(), max_known=20, **kw):
    got, have = [], set(map(str, have))
    c = client(api)
    out = ps.sweep(str(d), c, have, got.extend, max_known, max_id=20, **kw)
    return out, got, have


def test_walks_from_cursor_and_persists_it_after_every_batch(prof):
    api = FakeApi(range(1, 21))
    out, got, _ = run_sweep(prof, api, max_requests=1)
    assert out["stopped_reason"] == "pass_complete" and len(api.calls) == 1
    assert out["cursor_before"] == 1 and out["cursor_after"] == 1 and len(got) == 20   # wrapped
    assert state(prof)["completed_passes"] == 1 and state(prof)["last_run"]["fetched"] == 20


def test_resumes_from_saved_cursor_and_wraps_counting_passes(prof):
    api = FakeApi(range(1, 21))
    ps.save_json(str(prof / "sweep_state.json"), {**ps.initial_state(), "next_id": 15, "upper": 20})
    out, got, _ = run_sweep(prof, api)
    assert [r["user_id"] for r in got] == list(range(15, 21))
    assert out["cursor_before"] == 15 and out["stopped_reason"] == "pass_complete"
    assert state(prof)["completed_passes"] == 1 and state(prof)["next_id"] == 1


def test_skips_ids_in_db_and_in_ledger(prof):
    pr.save_ledger(str(prof / "sweep_not_found.json"), {"3": 1e12, "4": 1e12})
    api = FakeApi(range(1, 21))
    out, got, have = run_sweep(prof, api, have=[1, 2, 10])
    ids = {r["user_id"] for r in got}
    assert not ids & {1, 2, 3, 4, 10} and len(ids) == 15
    assert all(not {"1", "2", "3", "4", "10"} & set(c) for c in api.calls)


def test_unknown_ids_go_to_30_day_ledger_and_batches_are_split(prof):
    api = FakeApi(set(range(1, 21)) - {7})
    out, got, _ = run_sweep(prof, api, now=lambda: 1000.0)
    assert out["not_found"] == 1 and out["fetched"] == 19 and out["ids_checked"] == 20
    assert json.loads((prof / "sweep_not_found.json").read_text()) == {"7": 1000.0}
    assert 5 < len(api.calls) <= 11             # one 400 per halving level, plus the good halves
    assert pr.load_ledger(str(prof / "sweep_not_found.json"), 1000.0 + 20 * 86400, ttl=ps.SWEEP_TTL)
    assert not pr.load_ledger(str(prof / "sweep_not_found.json"), 1000.0 + 31 * 86400, ttl=ps.SWEEP_TTL)


def test_429_mid_sweep_keeps_progress_and_cursor_does_not_pass_unresolved_ids(prof):
    api = FakeApi(set(range(1, 21)) - {7}, rate_limit_after=3)
    out, got, _ = run_sweep(prof, api)
    assert out["stopped_reason"] == "429"
    st = state(prof)
    assert st["next_id"] == 1 and got                    # batch unresolved: cursor stays
    out2, got2, have2 = run_sweep(prof, FakeApi(set(range(1, 21)) - {7}),
                                  have={str(r["user_id"]) for r in got})
    assert {r["user_id"] for r in got} | {r["user_id"] for r in got2} == set(range(1, 21)) - {7}
    assert not {r["user_id"] for r in got} & {r["user_id"] for r in got2}   # nothing fetched twice


def test_request_budget_stops_between_batches_with_cursor_saved(prof):
    state_ = {**ps.initial_state(), "nf_checked": 10_000, "nf_not_found": 4_000}   # many holes: small batches
    ps.save_json(str(prof / "sweep_state.json"), state_)
    api = FakeApi(range(1, 21))
    out, got, _ = run_sweep(prof, api, max_requests=2)
    assert out["stopped_reason"] == "budget" and len(api.calls) == 2
    assert out["batch_size"] < 20 and state(prof)["next_id"] == out["cursor_after"] > 1


def test_batch_size_adapts_to_hole_rate():
    assert ps.plan_batch_size(0.0) == 200
    assert ps.plan_batch_size(0.01) in (25, 50)
    assert ps.plan_batch_size(0.5) <= 3
    assert ps.plan_batch_size(0.9) == 1
    assert ps.hole_rate(ps.initial_state()) == pytest.approx(0.01)


def test_upper_bound_is_known_plus_headroom_capped():
    assert ps.upper_bound(710_000, 10**9) == 760_000
    assert ps.upper_bound(862_645, 760_000) == 760_000
    assert ps.upper_bound(100, 760_000) == 50_100


# ------------------------------------------------------------ inside refresh

def seed(tmp_path, ids):
    f = tmp_path / "seed.jsonl"
    write_users(f, ids)
    return f


def refresh(tmp_path, api, ids_seen=(), **kw):
    kw.setdefault("sweep", True)
    kw.setdefault("sweep_max_id", 30)
    return pr.refresh(str(tmp_path / "profiles"), bootstrap_from=str(seed(tmp_path, range(1, 6))),
                      client=client(api), read_logs=lambda c, s: "".join(f"User: {i} | x\n" for i in ids_seen),
                      **kw)


def test_served_pass_runs_first_then_sweep_then_one_rebuild_and_rows_only_grow(tmp_path):
    api = FakeApi(range(1, 40))
    s = refresh(tmp_path, api, ids_seen=[35], sweep_max_id=30)
    assert api.calls[0] == ["35"]                       # served ids come first
    assert s["fetched"] == 1 and s["sweep"]["fetched"] == 25 and s["sweep"]["ids_checked"] == 25
    assert s["rows_before"] == 5 and s["rows_after"] == 5 + 1 + 25
    assert "35" not in {i for c in api.calls[1:] for i in c}
    line = json.loads((tmp_path / "profiles" / "refresh.log").read_text().splitlines()[-1])
    assert {"cursor_before", "cursor_after", "ids_checked", "fetched", "not_found", "requests",
            "stopped_reason"} <= set(line["sweep"])


def test_sweep_is_skipped_after_a_429_in_the_served_pass_and_off_without_the_flag(tmp_path):
    s = refresh(tmp_path, FakeApi([], rate_limit_after=0), ids_seen=[35])
    assert s["stopped_reason"] == "429" and s["sweep"]["stopped_reason"] == "skipped_429"
    assert not (tmp_path / "profiles" / "sweep_state.json").exists()
    api = FakeApi(range(1, 40))
    s = pr.refresh(str(tmp_path / "p2"), bootstrap_from=str(seed(tmp_path, [1])), client=client(api),
                   read_logs=lambda c, s_: "")
    assert "sweep" not in s and api.calls == []


def test_sweep_budget_is_separate_from_the_served_budget(tmp_path):
    api = FakeApi(range(1, 40))
    s = refresh(tmp_path, api, ids_seen=[35], max_requests=1, sweep_max_requests=1)
    assert s["stopped_reason"] == "done" and s["sweep"]["requests"] == 1 and len(api.calls) == 2


def test_sweep_only_skips_the_log_pass(tmp_path):
    api = FakeApi(range(1, 40))
    called = []
    s = pr.refresh(str(tmp_path / "profiles"), bootstrap_from=str(seed(tmp_path, range(1, 6))),
                   client=client(api), read_logs=lambda c, s_: called.append(1) or "",
                   sweep_only=True, sweep_max_id=30)
    assert not called and s["ids_seen"] == 0 and s["sweep"]["fetched"] == 25


def test_records_fetched_before_a_sweep_crash_still_reach_the_db(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    api = FakeApi(range(1, 70))
    real = ps.next_batch
    n = []
    monkeypatch.setattr(ps, "next_batch", lambda *a: boom() if n else (n.append(1), real(*a))[1])
    with pytest.raises(RuntimeError):
        refresh(tmp_path, api, sweep_max_id=60)
    assert pr.count_rows(str(tmp_path / "profiles" / "profiles.sqlite")) == 5 + 50     # the first batch (50 ids at the prior hole rate) survived
