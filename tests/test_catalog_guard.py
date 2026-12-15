"""M4 security: events for movies outside the catalog never reach training or evaluation."""

import json

import pandas as pd

from pipeline import catalog_guard
from pipeline.split import load_raw, load_split, split


def frames():
    return {"ratings": pd.DataFrame({"user_id": ["1", "2"], "movie_id": ["heat+1995", "AU0ItcbwV4Zt"]}),
            "watches": pd.DataFrame({"user_id": ["1", "3", "3"],
                                     "movie_id": ["heat+1995", "heat+19995", "ronin+1998"]})}


def catalog(tmp_path, ids=("heat+1995", "ronin+1998")):
    p = tmp_path / "movies.jsonl"
    p.write_text("".join(json.dumps({"id": i}) + "\n" for i in ids) + "not json\n")
    return str(p)


def test_unknown_movies_are_dropped_and_counted(tmp_path):
    out, info = catalog_guard.exclude_unknown_movies(frames(), catalog(tmp_path))
    assert list(out["ratings"]["movie_id"]) == ["heat+1995"]
    assert list(out["watches"]["movie_id"]) == ["heat+1995", "ronin+1998"]
    assert info["rows"] == {"ratings": {"before": 2, "removed": 1}, "watches": {"before": 3, "removed": 1}}
    assert (info["unknown_movie_ids"], info["unknown_random_strings"], info["unknown_title_like"]) == (2, 1, 1)
    assert info["users_with_unknown_movies"] == 2 and info["catalog_size"] == 2


def test_no_catalog_or_disabled_leaves_data_alone(tmp_path, monkeypatch):
    out, info = catalog_guard.exclude_unknown_movies(frames(), str(tmp_path / "missing.jsonl"))
    assert len(out["watches"]) == 3 and info["enabled"] is False and "no catalog" in info["reason"]
    monkeypatch.setenv("TEAM24_CATALOG_FILTER", "0")
    out, info = catalog_guard.exclude_unknown_movies(frames(), catalog(tmp_path))
    assert len(out["ratings"]) == 2 and info["enabled"] is False


def test_split_has_only_catalog_movies_and_records_the_filter(data_dir):
    raw = data_dir / "raw"
    with open(raw / "watches.csv", "a") as f:                   # inject junk into the fixture
        f.write("2026-10-01T10:01,1,AU0ItcbwV4ZtdJkKiG,0\n2026-10-01T10:02,3,heat+19995,0\n")
    _, watches, info = load_raw(str(raw))
    assert "AU0ItcbwV4ZtdJkKiG" not in set(watches["movie_id"])
    assert info["catalog_filter"]["rows"]["watches"]["removed"] == 2
    meta = split()
    train, test, saved = load_split()
    movies = {m for part in (train, test) for k in ("ratings", "watches") for _, m, _ in part.get(k, [])}
    assert not {"AU0ItcbwV4ZtdJkKiG", "heat+19995"} & movies
    assert saved["catalog_filter"]["enabled"] and meta["catalog_filter"]["unknown_movie_ids"] == 2


def test_security_audit_training_counts_unknown_movies(tmp_path):
    import pickle
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
    import security_audit as sa
    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "train_data.pkl").write_bytes(pickle.dumps(
        {"ratings": [("1", "heat+1995", 8.0)], "watches": [("1", "junk", 3.0), ("2", "ronin+1998", 40.0)]}))
    (proc / "test_data.pkl").write_bytes(pickle.dumps({"ratings": [], "watches": []}))
    r = sa.training(str(proc), catalog(tmp_path), "before")
    assert r["train_watches"] == {"rows": 2, "unknown_movie_rows": 1, "share": 0.5}
    assert r["train_ratings"]["unknown_movie_rows"] == 0
