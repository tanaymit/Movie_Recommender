"""
Shared fixtures: a tiny, fully synthetic data directory.

`data_dir` points TEAM24_DATA_DIR at tmp_path, so no test reads or writes the
real data/ snapshot, and nothing touches the network.
"""

import csv
import json
import os

import pytest


@pytest.fixture(autouse=True)
def _youth_filter_off_unless_asked(monkeypatch):
    """
    Tests written before the youth filter (pipeline/compliance.py) use users with no
    age, whom the filter would remove. They run with it off; tests of the filter turn
    it on with monkeypatch.setenv("TEAM24_YOUTH_FILTER", "1"). Production never sets
    the variable, so the filter is on there.
    """
    monkeypatch.setenv("TEAM24_YOUTH_FILTER", "0")

MOVIES = [
    {"id": "toy+story+1995", "genres": [{"name": "Animation"}, {"name": "Comedy"}],
     "overview": "Toys come to life in a playful animated comedy."},
    {"id": "shrek+2001", "genres": [{"name": "Animation"}, {"name": "Comedy"}],
     "overview": "An ogre and a donkey in an animated fairy tale comedy."},
    {"id": "alien+1979", "genres": [{"name": "Horror"}, {"name": "Science Fiction"}],
     "overview": "A space crew is hunted by an alien creature."},
    {"id": "the+thing+1982", "genres": [{"name": "Horror"}, {"name": "Science Fiction"}],
     "overview": "An alien shapeshifter terrorizes an antarctic research station."},
    {"id": "heat+1995", "genres": [{"name": "Action"}, {"name": "Crime"}],
     "overview": "A detective hunts a crew of professional thieves."},
    {"id": "ronin+1998", "genres": [{"name": "Action"}, {"name": "Crime"}],
     "overview": "Mercenaries chase a mysterious briefcase across France."},
]
MOVIE_IDS = [m["id"] for m in MOVIES]

USERS = [
    {"user_id": 1, "age": 30, "gender": "F", "occupation": "scientist",
     "self_description_likes": "I like alien horror and science fiction."},
    {"user_id": 2, "age": 9, "gender": "M", "occupation": "K-12 student",
     "self_description_likes": "Animated comedy movies."},
    {"user_id": 9, "age": 40, "gender": "M", "occupation": "writer",
     "self_description_likes": "Science fiction about aliens in space."},
]

# (timestamp, user, movie, rating). Times are minutes after 10:00 on one day.
RATINGS = [
    ("2026-10-01T10:00:00", "1", "alien+1979", 9),
    ("2026-10-01T10:01:00", "1", "the+thing+1982", 8),
    ("2026-10-01T10:02:00", "2", "toy+story+1995", 9),
    ("2026-10-01T10:03:00", "2", "alien+1979", 2),
    ("2026-10-01T10:04:00", "3", "heat+1995", 7),
    ("2026-10-01T10:05:00", "3", "ronin+1998", 8),
    ("2026-10-01T10:06:00", "4", "shrek+2001", 6),
    ("2026-10-01T10:07:00", "4", "toy+story+1995", 9),
    # ---- test period: cutoff = 10:08 (index int(11 * 0.8) = 8) ----
    ("2026-10-01T10:08:00", "2", "shrek+2001", 10),      # watched before cutoff -> dropped
    ("2026-10-01T10:08:30", "3", "alien+1979", 9),       # novel -> the one positive
    ("2026-10-01T10:09:00", "1", "alien+1979", 10),      # rated before cutoff -> dropped
]
CUTOFF = "2026-10-01 10:08:00"


def watch_rows(ts_prefix, user, movie, minutes, start_minute=0):
    """One raw row per watched minute, like the Kafka stream."""
    return [(f"{ts_prefix}:{i:02d}", user, movie, start_minute + i) for i in range(minutes)]


WATCHES = (
    watch_rows("2026-10-01T10:00", "3", "heat+1995", 40)            # 40 min before cutoff
    + watch_rows("2026-10-01T10:05", "2", "shrek+2001", 5)          # watched pre-cutoff, rated in test
    + watch_rows("2026-10-01T10:07", "5", "ronin+1998", 3)
    + watch_rows("2026-10-01T10:30", "1", "heat+1995", 50)          # entirely after the cutoff
)


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """TEAM24_DATA_DIR with raw ratings/watches/movies/users written."""
    monkeypatch.setenv("TEAM24_DATA_DIR", str(tmp_path))
    raw = tmp_path / "raw"
    write_csv(str(raw / "ratings.csv"), ["timestamp", "user_id", "movie_id", "rating"], RATINGS)
    write_csv(str(raw / "watches.csv"), ["timestamp", "user_id", "movie_id", "minute_segment"],
              WATCHES)
    write_jsonl(str(raw / "movies.jsonl"), MOVIES)
    write_jsonl(str(raw / "users.jsonl"), USERS)
    return tmp_path


@pytest.fixture
def toy_train():
    """A small ModelInterface-format training set over MOVIES."""
    ratings = [("1", "alien+1979", 9.0), ("1", "the+thing+1982", 8.0),
               ("2", "toy+story+1995", 9.0), ("2", "shrek+2001", 8.0),
               ("3", "heat+1995", 7.0), ("4", "toy+story+1995", 9.0),
               ("4", "alien+1979", 3.0), ("5", "ronin+1998", 9.0)]
    watches = [("3", "ronin+1998", 40.0), ("5", "heat+1995", 90.0), ("6", "toy+story+1995", 20.0)]
    return {"ratings": ratings, "watches": watches}
