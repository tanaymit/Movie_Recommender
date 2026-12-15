"""Shared loaders and watch aggregation (pipeline/data.py). Regression tests for C1."""

import pandas as pd
import pytest

from pipeline import data as pdata


def frame(rows):
    df = pd.DataFrame(rows, columns=["timestamp", "user_id", "movie_id", "minute_segment"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def test_aggregate_counts_minute_rows_per_pair():
    raw = frame([
        ("2026-10-01T10:00:00", "1", "heat+1995", 0),
        ("2026-10-01T10:01:00", "1", "heat+1995", 1),
        ("2026-10-01T10:02:00", "1", "heat+1995", 2),
        ("2026-10-01T10:00:00", "2", "heat+1995", 0),
        ("2026-10-01T10:00:00", "1", "ronin+1998", 7),
    ])
    agg = pdata.aggregate_watches(raw)
    assert list(agg.columns) == ["user_id", "movie_id", "minutes_watched"]
    got = {(u, m): n for u, m, n in agg.itertuples(index=False)}
    assert got == {("1", "heat+1995"): 3, ("2", "heat+1995"): 1, ("1", "ronin+1998"): 1}


def test_aggregate_empty_and_none():
    for empty in (None, pdata.empty_watches()):
        agg = pdata.aggregate_watches(empty)
        assert len(agg) == 0
        assert list(agg.columns) == ["user_id", "movie_id", "minutes_watched"]


def test_raw_watches_have_no_minutes_column_but_aggregate_does(data_dir):
    """C1: tuning read r.minutes_watched from raw rows; only the aggregate has it."""
    raw = pdata.load_watches()
    assert "minutes_watched" not in raw.columns
    agg = pdata.aggregate_watches(raw)
    triples = pdata.to_triples(agg, "minutes_watched")
    assert ("3", "heat+1995", 40.0) in triples
    assert ("1", "heat+1995", 50.0) in triples


def test_load_ratings_parses_types(data_dir):
    df = pdata.load_ratings()
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["user_id"].map(type).eq(str).all()
    assert len(df) == 11


def test_load_ratings_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        pdata.load_ratings(str(tmp_path / "nope.csv"))


def test_load_watches_missing_file_is_empty(tmp_path):
    assert len(pdata.load_watches(str(tmp_path / "nope.csv"))) == 0


def test_load_watches_without_timestamp_is_rejected(tmp_path):
    path = tmp_path / "watches.csv"
    path.write_text("user_id,movie_id,minutes_watched\n1,heat+1995,30\n")
    with pytest.raises(ValueError):
        pdata.load_watches(str(path))


def test_pair_index_and_to_triples():
    df = pd.DataFrame({"user_id": [1, 2], "movie_id": ["a", "b"], "rating": [7, 3]})
    assert list(pdata.pair_index(df)) == [("1", "a"), ("2", "b")]
    assert pdata.to_triples(df, "rating") == [("1", "a", 7.0), ("2", "b", 3.0)]


def test_loaders_drop_bad_rows_and_count_them(tmp_path, capsys):
    """Item 1: a corrupt timestamp or value must not crash split/tune/run."""
    r = tmp_path / "ratings.csv"
    r.write_text("timestamp,user_id,movie_id,rating\n"
                 "2026-10-01T10:00:00,1,a,7\n"
                 "2026-13-45T99:99:99,1,b,7\n"
                 "not-a-time,2,c,8\n"
                 "2026-10-01T10:01:00,2,d,seven\n"
                 "2026-10-01T10:02:00,,e,5\n")
    df = pdata.load_ratings(str(r))
    assert list(df["movie_id"]) == ["a"]
    assert df.attrs["dropped_bad_rows"] == 4
    assert "dropped 4 of 5" in capsys.readouterr().out
    w = tmp_path / "watches.csv"
    w.write_text("timestamp,user_id,movie_id,minute_segment\n"
                 "2026-10-01T10:00:00,1,a,0\n"
                 "2026-99-01T10:00:00,1,a,1\n"
                 "2026-10-01T10:00:00,1,a,x\n")
    assert len(pdata.load_watches(str(w))) == 1


def test_aggregate_counts_distinct_minutes_not_duplicate_rows():
    """Item 7: a re-requested minute is not another minute watched."""
    raw = frame([
        ("2026-10-01T10:00:00", "1", "heat+1995", 0),
        ("2026-10-01T10:00:01", "1", "heat+1995", 0),
        ("2026-10-01T10:00:02", "1", "heat+1995", 0),
        ("2026-10-01T10:01:00", "1", "heat+1995", 1),
    ])
    assert pdata.aggregate_watches(raw)["minutes_watched"].tolist() == [2]
