"""Red-team R05 (future-dated flood) regression for pipeline/split.py."""

import json

import pandas as pd

from pipeline import split
from conftest import CUTOFF


def flood(data_dir, n=7000, ts="2099-01-01T00:00:00"):
    with open(data_dir / "raw" / "ratings.csv", "a") as f:
        f.writelines(f"{ts},{980000000 + i},heat+1995,10\n" for i in range(n))


def test_future_dated_flood_does_not_move_the_cutoff(data_dir):
    clean = split.split()
    flood(data_dir)
    with open(data_dir / "raw" / "watches.csv", "a") as f:
        f.write("2099-01-01T00:00:00,1,heat+1995,0\n")
    meta = split.split()
    assert meta["cutoff_time"] == clean["cutoff_time"] == CUTOFF
    assert meta["test_ratings"] == clean["test_ratings"]
    saved = json.loads((data_dir / "processed" / "split_meta.json").read_text())
    assert saved["dropped_future_events"] == {"ratings": 7000, "watches": 1}
    assert saved["dropped_before_floor"] == {"ratings": 0, "watches": 0}


def test_limit_is_ingest_time_plus_skew(data_dir):
    """Recorded ingest time wins over the wall clock; 1 h of skew is allowed."""
    (data_dir / "raw" / "ingest_stats.json").write_text(
        json.dumps({"ingested_at": "2026-10-01T10:30:00+00:00", "rows": {}}))
    flood(data_dir, n=3, ts="2026-10-01T11:29:00")     # inside the skew: kept
    flood(data_dir, n=2, ts="2026-10-01T11:31:00")     # after it: dropped
    meta = split.split()
    assert meta["event_time_limit"] == "2026-10-01 11:30:00"
    assert meta["dropped_future_events"]["ratings"] == 2


def test_events_before_the_floor_are_dropped(data_dir):
    flood(data_dir, n=4, ts="1970-01-01T00:00:00")
    meta = split.split()
    assert meta["dropped_before_floor"]["ratings"] == 4
    assert meta["cutoff_time"] == CUTOFF


def test_all_data_drops_future_events_too(data_dir):
    flood(data_dir, n=10)
    train_data, meta = split.load_all_data()
    assert meta["dropped_future_events"]["ratings"] == 10
    assert pd.Timestamp(meta["data_end"]).year == 2026
