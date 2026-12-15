"""
Shared data helpers used by split, tune, train and evaluate.

The one place that turns raw per-minute watch rows into minutes_watched
(carry-over C1: tuning used to read a minutes_watched column that raw
watches.csv does not have).

Loaders never crash on a bad row: unparseable timestamps, missing IDs and
non-numeric ratings/minutes are dropped and the count is logged, so one
corrupted line in a 40M-line CSV cannot stop split, tune or run.
"""

import logging
import os

import pandas as pd

from pipeline import config

logger = logging.getLogger("pipeline.data")

ID_DTYPES = {"user_id": str, "movie_id": str}


def clean_rows(df, value_col, name):
    """
    Parse timestamps and value_col leniently, drop rows that fail, log the count.

    errors="coerce" turns '2026-13-45T99:99:99' into NaT instead of raising.
    """
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    bad = df["timestamp"].isna() | df[value_col].isna() | \
        df["user_id"].isna() | df["movie_id"].isna()
    if bad.any():
        msg = f"{name}: dropped {int(bad.sum()):,} of {len(df):,} rows with a bad timestamp, ID or {value_col}"
        logger.warning(msg)
        print(f"WARNING: {msg}")
        df = df[~bad].copy()
    df.attrs["dropped_bad_rows"] = int(bad.sum())
    return df


def load_ratings(path=None):
    """Raw ratings.csv -> DataFrame[timestamp (datetime), user_id, movie_id, rating]."""
    path = path or config.raw_path("ratings.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run `python -m pipeline ingest` first.")
    df = pd.read_csv(path, dtype={**ID_DTYPES, "timestamp": str, "rating": str})
    return clean_rows(df, "rating", os.path.basename(path))


def load_watches(path=None):
    """
    Raw watches.csv -> DataFrame[timestamp, user_id, movie_id, minute_segment(, minutes)].
    Per-minute layout: one row per requested minute. Compacted layout (pipeline.merge
    --compact-watches): one row per (user, movie, clock hour) with `minutes` = distinct
    segments in that hour and the hour's LAST timestamp. Missing file -> empty frame.
    """
    path = path or config.raw_path("watches.csv")
    if not os.path.exists(path):
        print(f"No watches at {path}; continuing with ratings only.")
        return empty_watches()
    df = pd.read_csv(path, dtype={**ID_DTYPES, "timestamp": str, "minute_segment": str, "minutes": str})
    if "timestamp" not in df.columns:
        # Pre-M1 files had no timestamp, so they cannot be split by time.
        raise ValueError(f"{path} has no timestamp column; re-run ingest.")
    if "minutes" in df.columns:
        df = clean_rows(df, "minutes", os.path.basename(path))
        df["minute_segment"] = pd.to_numeric(df["minute_segment"], errors="coerce")
        return df
    return clean_rows(df, "minute_segment", os.path.basename(path))


def empty_watches():
    return pd.DataFrame({
        "timestamp": pd.Series(dtype="datetime64[ns]"),
        "user_id": pd.Series(dtype=str),
        "movie_id": pd.Series(dtype=str),
        "minute_segment": pd.Series(dtype="int64"),
    })


def aggregate_watches(watches):
    """
    Per-minute watch rows -> DataFrame[user_id, movie_id, minutes_watched].

    minutes_watched is the number of DISTINCT minute segments for the pair:
    the stream repeats some requests (15k duplicate rows in the M1 snapshot),
    and a re-requested minute is not another minute watched. Filter by time
    BEFORE calling this, so a session that crosses the cutoff only counts its
    pre-cutoff minutes.

    Compacted rows (a `minutes` column) already hold the distinct count per hour,
    so they are summed per pair.
    """
    if watches is None or len(watches) == 0:
        return pd.DataFrame({"user_id": pd.Series(dtype=str),
                             "movie_id": pd.Series(dtype=str),
                             "minutes_watched": pd.Series(dtype="int64")})
    grouped = watches.groupby(["user_id", "movie_id"], observed=True, sort=True)
    if "minutes" in watches.columns:
        agg = grouped["minutes"].sum()
    else:
        agg = grouped["minute_segment"].nunique()
    return agg.astype("int64").reset_index(name="minutes_watched")


def to_triples(df, value_col):
    """DataFrame -> [(user_id, movie_id, float(value))], the ModelInterface format."""
    return [(str(u), str(m), float(v))
            for u, m, v in zip(df["user_id"], df["movie_id"], df[value_col])]


def pair_index(df):
    """(user_id, movie_id) pairs of a frame as a MultiIndex, for fast isin()."""
    return pd.MultiIndex.from_arrays([df["user_id"].astype(str), df["movie_id"].astype(str)])
