import json
from collections import Counter

import pytest

from pipeline.e2_analysis import compare_clusters
from pipeline.fairness import age_band, audit, concentration, gini, load_attributes

USERS = [
    {"user_id": 1, "gender": "M", "age": 30},
    {"user_id": 2, "gender": "F", "age": 30},
    {"user_id": 3, "gender": "F", "age": 70},
    {"user_id": 4, "gender": "M", "age": 10},
]


def write_inputs(tmp_path, rows, events, users=USERS):
    log = tmp_path / "requests.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    snap = tmp_path / "events.log"
    snap.write_text("\n".join(events))
    users_file = tmp_path / "users.jsonl"
    users_file.write_text("".join(json.dumps(u) + "\n" for u in users))
    return str(log), str(snap), str(users_file)


def request_row(rid, uid, time, recs):
    return dict(request_id=rid, user_id=uid, ts=f"2026-12-01T{time}+00:00",
                model_version="v1", route="cold_start", recs=recs)


def test_hit_at_20_per_group_counts_only_shown_titles(tmp_path):
    rows = [request_row(f"r{u}", str(u), "10:00:00", ["a", "b"]) for u in (1, 2, 3, 4)]
    events = [
        "2026-12-01T10:15:00,1,GET /data/m/a/1.mpg",   # shown -> hit
        "2026-12-01T10:15:00,2,GET /data/m/c/1.mpg",   # not shown -> no hit
        "2026-12-01T10:30:00,3,GET /data/m/b/1.mpg",   # shown -> hit
    ]
    log, snap, users = write_inputs(tmp_path, rows, events)
    r = audit(log, users, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=30)

    per_gender = r["r1_hit_at_20"]["per_gender"]
    assert per_gender["M"]["hit_at_20"] == 0.5          # user 1 hit, user 4 none
    assert per_gender["F"]["hit_at_20"] == 0.5          # user 3 hit, user 2 watched an unshown title
    per_age = r["r1_hit_at_20"]["per_age_band"]
    assert per_age["25-34"]["hit_at_20"] == 0.5
    assert per_age["55+"]["hit_at_20"] == 1.0
    assert per_age["<18"]["hit_at_20"] == 0.0
    assert r["r1_hit_at_20"]["gender_F_vs_M"]["difference"] == 0.0


def test_watch_continuations_are_not_plays(tmp_path):
    """Only minute 1 starts a play; minute 5 of the same title must not count."""
    rows = [request_row("r1", "1", "10:00:00", ["a"])]
    log, snap, users = write_inputs(tmp_path, rows, ["2026-12-01T10:15:00,1,GET /data/m/a/5.mpg"])
    r = audit(log, users, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=30)
    assert r["r1_hit_at_20"]["per_gender"]["M"]["hit_at_20"] == 0.0
    assert r["stats"].get("plays_kept", 0) == 0


def test_next_request_truncates_the_outcome_window(tmp_path):
    """A play after the user's next request belongs to that request, not this one."""
    rows = [request_row("r1", "1", "10:00:00", ["a"]), request_row("r2", "1", "10:05:00", ["z"])]
    log, snap, users = write_inputs(tmp_path, rows, ["2026-12-01T10:30:00,1,GET /data/m/a/1.mpg"])
    r = audit(log, users, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=30)
    m = r["r1_hit_at_20"]["per_gender"]["M"]
    assert (m["requests"], m["hits"]) == (2, 0)


def test_requests_after_end_are_exposure_free_but_still_bound_the_window(tmp_path):
    """A request past `end` is not measured, but it still truncates the one before it."""
    rows = [request_row("r1", "1", "10:50:00", ["a"]), request_row("r2", "1", "11:10:00", ["z"])]
    log, snap, users = write_inputs(tmp_path, rows, ["2026-12-01T11:30:00,1,GET /data/m/a/1.mpg"])
    r = audit(log, users, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=30)
    m = r["r1_hit_at_20"]["per_gender"]["M"]
    assert m["requests"] == 1 and m["hits"] == 0
    assert r["r2_exposure_concentration"]["all"]["slots"] == 1


def test_users_without_attributes_are_counted_not_guessed(tmp_path):
    rows = [request_row("r1", "1", "10:00:00", ["a"]), request_row("r9", "999", "10:00:00", ["a"])]
    log, snap, users = write_inputs(tmp_path, rows, [])
    r = audit(log, users, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=30)
    assert r["stats"]["requests_without_attributes"] == 1
    assert r["r1_hit_at_20"]["per_gender"]["M"]["requests"] == 1


def test_missing_gender_or_age_excluded_from_that_grouping_only(tmp_path):
    users = [{"user_id": 1, "gender": None, "age": 30}, {"user_id": 2, "gender": "F", "age": None}]
    rows = [request_row("r1", "1", "10:00:00", ["a"]), request_row("r2", "2", "10:00:00", ["a"])]
    log, snap, users_file = write_inputs(tmp_path, rows, [], users)
    r = audit(log, users_file, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=30)
    assert r["r1_hit_at_20"]["per_age_band"]["25-34"]["requests"] == 1   # user 1 has an age
    assert r["r1_hit_at_20"]["per_gender"]["F"]["requests"] == 1         # user 2 has a gender
    assert r["stats"]["requests_without_gender"] == 1
    assert r["stats"]["requests_without_age"] == 1


def test_exposure_concentration_is_reported_without_a_snapshot(tmp_path):
    rows = [request_row(f"r{i}", "1", "10:00:00", ["a", "b"]) for i in range(1)]
    rows += [request_row("r2", "2", "10:01:00", ["a", "a"])]
    log, _, users = write_inputs(tmp_path, rows, [])
    r = audit(log, users, [], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=30)
    allc = r["r2_exposure_concentration"]["all"]
    assert allc["slots"] == 4 and allc["distinct_titles"] == 2
    assert r["r2_exposure_concentration"]["gender=F"]["top20_share"] == 1.0


def test_window_validation():
    with pytest.raises(ValueError):
        audit([], "u", [], "2026-12-01T11:00:00Z", "2026-12-01T10:00:00Z", "2026-12-01T12:00:00Z")
    with pytest.raises(ValueError):   # less than an hour of outcomes after end
        audit([], "u", [], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z", "2026-12-01T11:30:00Z")


def test_age_band_edges_and_unusable_values():
    assert [age_band(a) for a in (0, 17, 18, 24, 25, 34, 35, 44, 45, 54, 55, 200)] == [
        "<18", "<18", "18-24", "18-24", "25-34", "25-34",
        "35-44", "35-44", "45-54", "45-54", "55+", "55+"]
    assert all(age_band(v) is None for v in (None, True, False, "30", 30.5, -1, 201))


def test_load_attributes_normalises_ids_and_rejects_bad_gender(tmp_path):
    f = tmp_path / "u.jsonl"
    f.write_text(json.dumps({"user_id": 7, "gender": "X", "age": 30}) + "\n"
                 + json.dumps({"user_id": 8, "gender": "F", "age": 30}) + "\n"
                 + "not json\n")
    got = load_attributes(str(f))
    assert got["7"]["gender"] is None and got["7"]["age_band"] == "25-34"
    assert got["8"]["gender"] == "F"


def test_gini_and_concentration_edges():
    assert gini([5, 5, 5]) == 0.0
    assert gini([]) is None and gini([0, 0]) is None
    assert gini([1, 99]) > 0.4
    empty = concentration({}, top_n=20)
    assert empty["slots"] == 0 and empty["top20_share"] is None


def test_compare_clusters_direction_is_other_minus_reference():
    groups = {g: {str(i): Counter(hits=h, requests=1) for i in range(20)}
              for g, h in [("M", 1), ("F", 0)]}
    r = compare_clusters(groups, "hits", "requests", samples=30, arms=("M", "F"))
    assert r["difference"] == -1.0           # F is worse than the M reference
    assert r["M"]["value"] == 1.0 and r["F"]["value"] == 0.0


def test_cluster_interval_brackets_the_point_estimate_and_needs_two_users():
    from pipeline.fairness import cluster_interval
    rows = [Counter(hits=1, requests=1) for _ in range(30)] + [Counter(hits=0, requests=1) for _ in range(30)]
    low, high = cluster_interval(rows, "hits", "requests", samples=400)
    assert low < 0.5 < high                      # true rate is 0.5
    assert cluster_interval([Counter(hits=1, requests=1)], "hits", "requests") is None
    assert cluster_interval([Counter(hits=0, requests=0)] * 5, "hits", "requests") is None


def test_per_group_summary_carries_a_confidence_interval(tmp_path):
    rows = [request_row(f"r{i}", str(1 + i % 2), f"10:{i:02d}:00", ["a"]) for i in range(12)]
    log, snap, users = write_inputs(tmp_path, rows, [])
    r = audit(log, users, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=200)
    for group in r["r1_hit_at_20"]["per_gender"].values():
        assert group["ci95"] is None or len(group["ci95"]) == 2


def test_the_monitoring_probe_is_excluded_by_default(tmp_path):
    """120934 is a 30 s synthetic probe (monitoring/README.md), not a user.

    One cluster that large dominates the bootstrap for whichever groups it is in,
    so leaving it in widens those intervals instead of tightening them.
    """
    users = USERS + [{"user_id": 120934, "gender": "M", "age": 27}]
    rows = [request_row("r1", "1", "10:00:00", ["a"])]
    rows += [request_row(f"p{i}", "120934", f"10:{i:02d}:00", ["a"]) for i in range(30)]
    log, snap, users_file = write_inputs(tmp_path, rows, [], users)

    r = audit(log, users_file, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=50)
    assert r["stats"]["probe_requests_excluded"] == 30
    assert r["r1_hit_at_20"]["per_gender"]["M"]["requests"] == 1      # the real user only
    assert r["r2_exposure_concentration"]["all"]["slots"] == 1        # and its slots are gone
    assert r["excluded_users"] == ["120934"]

    raw = audit(log, users_file, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
                "2026-12-01T12:00:00Z", samples=50, exclude_users=())
    assert raw["r1_hit_at_20"]["per_gender"]["M"]["requests"] == 31   # opt back in
    assert "probe_requests_excluded" not in raw["stats"]


def test_extra_ids_can_be_excluded(tmp_path):
    rows = [request_row("r1", "1", "10:00:00", ["a"]), request_row("r2", "2", "10:00:00", ["a"])]
    log, snap, users_file = write_inputs(tmp_path, rows, [])
    r = audit(log, users_file, [snap], "2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z",
              "2026-12-01T12:00:00Z", samples=50, exclude_users={"2"})
    assert "F" not in r["r1_hit_at_20"]["per_gender"]
    assert r["r1_hit_at_20"]["per_gender"]["M"]["requests"] == 1
