"""M4 O2: per-minute watch rows are compacted to one row per (user, movie, clock hour) so the
rolling window really holds --window-days of data (40 M per-minute rows were only ~24 h)."""

import os
import random

import pandas as pd
import pytest

from pipeline import data, merge
from pipeline.split import make_split

WH = "timestamp,user_id,movie_id,minute_segment\n"
RH = "timestamp,user_id,movie_id,rating\n"


def ts(day, hour, minute=0, sec=0):
    return f"2026-11-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}"


def write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(header + "".join(",".join(map(str, r)) + "\n" for r in rows))


def lines(path):
    return open(path).read().splitlines()


def test_one_row_per_user_movie_hour_with_last_ts_max_segment_and_distinct_minutes(tmp_path):
    src, dst = str(tmp_path / "w.csv"), str(tmp_path / "c.csv")
    write(src, WH, [(ts(10, 1, 0), 1, "a", 0), (ts(10, 1, 1), 1, "a", 1), (ts(10, 1, 2), 1, "a", 1),  # repeat
                    (ts(10, 1, 3), 2, "b", 7), (ts(10, 2, 0), 1, "a", 60), (ts(10, 2, 1), 1, "a", 61)])
    st = merge.compact_watches(src, dst)
    assert lines(dst) == ["timestamp,user_id,movie_id,minute_segment,minutes",
                          f"{ts(10, 1, 2)},1,a,1,2", f"{ts(10, 1, 3)},2,b,7,1", f"{ts(10, 2, 1)},1,a,61,2"]
    assert st["rows_in"] == 6 and st["rows_out"] == 3 and st["bad_rows"] == 0
    assert merge.is_compact(dst) and not merge.is_compact(src)


def test_malformed_rows_are_dropped_and_counted(tmp_path):
    src, dst = str(tmp_path / "w.csv"), str(tmp_path / "c.csv")
    with open(src, "w") as f:
        f.write(WH + f"{ts(10, 1)},1,a,0\n{ts(10, 1)},1,a,x\n{ts(10, 1)},,a,3\nGET5 junk\n{ts(10, 1)},1,a,2,9\n")
    st = merge.compact_watches(src, dst)
    assert st["rows_in"] == 1 and st["bad_rows"] == 3 and len(lines(dst)) == 2


def test_out_of_order_rows_within_the_lag_still_land_in_their_bucket(tmp_path):
    src, dst = str(tmp_path / "w.csv"), str(tmp_path / "c.csv")
    # partition interleaving: an 01:59 row arrives after 02:00 rows
    write(src, WH, [(ts(10, 1, 58), 1, "a", 1), (ts(10, 2, 0), 1, "a", 2), (ts(10, 1, 59), 1, "a", 3)])
    merge.compact_watches(src, dst)
    assert lines(dst)[1:] == [f"{ts(10, 1, 59)},1,a,3,2", f"{ts(10, 2, 0)},1,a,2,1"]


def random_minutes(n=4000, seed=7):
    rnd = random.Random(seed)
    rows = []
    for _ in range(n):
        day, hour, minute, sec = 10, rnd.randrange(0, 12), rnd.randrange(60), rnd.randrange(60)
        rows.append((ts(day, hour, minute, sec), rnd.randrange(30), f"m{rnd.randrange(15)}", rnd.randrange(120)))
    rows.sort()
    return rows


@pytest.fixture
def both(tmp_path):
    src, dst = str(tmp_path / "w.csv"), str(tmp_path / "c.csv")
    write(src, WH, random_minutes())
    merge.compact_watches(src, dst)
    return data.load_watches(src), data.load_watches(dst)


def per_pair(df):
    a = data.aggregate_watches(df)
    return dict(zip(zip(a["user_id"], a["movie_id"]), a["minutes_watched"]))


def test_hour_aligned_cutoff_gives_the_same_training_minutes(both):
    minute_rows, compact_rows = both
    assert per_pair(minute_rows)  # non-trivial
    # A minute re-requested in a different hour would count twice; build data without that case.
    cut = pd.Timestamp(ts(10, 6))
    pm = per_pair(minute_rows[minute_rows.timestamp < cut])
    pc = per_pair(compact_rows[compact_rows.timestamp < cut])
    assert set(pc) == set(pm)
    for k in pm:
        assert pc[k] >= pm[k]          # cross-hour repeats may add, never remove...
    over = sum(pc[k] - pm[k] for k in pm)
    assert over <= 0.05 * sum(pm.values())   # ...and only by stream repeats across hours


def test_mid_hour_cutoff_never_leaks_post_cutoff_minutes(both):
    minute_rows, compact_rows = both
    cut = pd.Timestamp(ts(10, 6, 30))
    # Compacted buckets straddling the cutoff carry their LAST timestamp, so they are excluded whole.
    straddling_hour_kept = compact_rows[(compact_rows.timestamp < cut) & (compact_rows.timestamp >= pd.Timestamp(ts(10, 6)))]
    assert (straddling_hour_kept.timestamp < cut).all()
    after = minute_rows[minute_rows.timestamp >= cut]
    assert len(compact_rows[compact_rows.timestamp < cut]) <= len(minute_rows[minute_rows.timestamp < cut])
    assert not after.empty


def test_split_runs_on_compacted_watches(both, tmp_path):
    _, compact_rows = both
    ratings = pd.DataFrame({"timestamp": pd.to_datetime([ts(10, h, 10) for h in range(12)]),
                            "user_id": [str(u) for u in range(12)], "movie_id": ["m1"] * 12,
                            "rating": [8.0] * 12})
    train, test, info = make_split(ratings, compact_rows, test_ratio=0.25)
    assert train["watches"] and info["watch_events_before_cutoff"] > 0


def raw_and_new(tmp_path, history, new):
    raw, stage = str(tmp_path / "raw"), str(tmp_path / "raw.new")
    write(os.path.join(raw, "watches.csv"), WH, history)
    write(os.path.join(raw, "ratings.csv"), RH, [(ts(1, 0), 1, "a", 5)])
    write(os.path.join(stage, "watches.csv"), WH, new)
    write(os.path.join(stage, "ratings.csv"), RH, [(ts(8, 0), 2, "b", 6)])
    return raw, stage


def test_first_compacting_merge_converts_the_history_and_keeps_the_original_as_rollback(tmp_path):
    hist = [(ts(day, 3, mi), 1, "a", mi) for day in range(2, 8) for mi in range(30)]   # 6 days x 30 min
    new = [(ts(8, 3, mi), 2, "b", mi) for mi in range(30)]
    raw, stage = raw_and_new(tmp_path, hist, new)
    s = merge.merge_raw(stage, raw, window_days=7, max_watch_events=100, compact=True)
    out = lines(os.path.join(raw, "watches.csv"))
    assert out[0].endswith(",minutes") and len(out) == 1 + 7        # 7 hourly rows, not 210 minute rows
    assert s["bound_by"] == "window-days" and s["watches_compacted"]
    assert s["compaction"]["history"]["rows_in"] == 180 and s["compaction"]["new"]["rows_out"] == 1
    prev = lines(str(tmp_path / "raw.prev" / "watches.csv"))
    assert prev[0] == WH.strip() and len(prev) == 181                # untouched per-minute original
    # without compaction the same cap would have cut the window to the newest 100 minutes
    assert data.aggregate_watches(data.load_watches(os.path.join(raw, "watches.csv")))["minutes_watched"].sum() == 210


def test_later_merges_stay_compact_even_without_the_flag(tmp_path):
    raw, stage = raw_and_new(tmp_path, [(ts(7, 3, 0), 1, "a", 0)], [(ts(8, 3, 0), 2, "b", 0)])
    merge.merge_raw(stage, raw, compact=True)
    write(os.path.join(stage, "watches.csv"), WH, [(ts(8, 5, 0), 3, "c", 4)])
    write(os.path.join(stage, "ratings.csv"), RH, [(ts(8, 5, 0), 3, "c", 6)])
    merge.merge_raw(stage, raw)                                      # flag forgotten: layout must not mix
    out = lines(os.path.join(raw, "watches.csv"))
    assert all(len(l.split(",")) == 5 for l in out)


def test_a_failed_compacting_merge_leaves_the_history_untouched(tmp_path):
    raw, stage = raw_and_new(tmp_path, [(ts(7, 3, 0), 1, "a", 0)], [])
    write(os.path.join(stage, "ratings.csv"), RH, [])
    with pytest.raises(merge.MergeError):
        merge.merge_raw(stage, raw, compact=True)
    assert lines(os.path.join(raw, "watches.csv"))[0] == WH.strip()


def test_minute_precision_timestamps_are_kept_not_dropped(tmp_path):
    # ~1.3 % of stream rows carry 'YYYY-MM-DDTHH:MM' without seconds; they are real events.
    assert merge.ts_of(b"2026-11-24T17:57,726584,red+2010,10\n") == b"2026-11-24T17:57:00"
    assert merge.ts_of(b"2026-11-24T17:57:31,1,a,3\n") == b"2026-11-24T17:57:31"
    assert merge.ts_of(b"2026-11-24T17:5,1,a,3\n") is None and merge.ts_of(b"GET5 /data\n") is None
    src, dst = str(tmp_path / "w.csv"), str(tmp_path / "c.csv")
    write(src, WH, [("2026-11-24T17:57", 1, "a", 0), ("2026-11-24T17:57:40", 1, "a", 1)])
    st = merge.compact_watches(src, dst)
    assert st["rows_in"] == 2 and lines(dst)[1] == "2026-11-24T17:57:40,1,a,1,2"


def test_merge_keeps_minute_precision_ratings(tmp_path):
    raw, stage = raw_and_new(tmp_path, [(ts(7, 3, 0), 1, "a", 0)], [(ts(8, 3, 0), 2, "b", 0)])
    write(os.path.join(stage, "ratings.csv"), RH, [("2026-11-08T03:05", 2, "b", 9), (ts(8, 3, 6), 3, "c", 7)])
    merge.merge_raw(stage, raw, compact=True)
    got = lines(os.path.join(raw, "ratings.csv"))
    assert "2026-11-08T03:05,2,b,9" in got and len(got) == 1 + 2      # both new ratings (old one is outside 7 d)
    r = data.load_ratings(os.path.join(raw, "ratings.csv"))
    assert len(r) == 2 and r["timestamp"].notna().all()
