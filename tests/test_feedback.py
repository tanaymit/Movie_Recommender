"""M4 feedback loop: interactions our recommendations caused do not count toward popularity."""

import json
import pickle

import pandas as pd

from pipeline import feedback
from pipeline.cold_start import training_counts
from pipeline.split import split


def log_dir(tmp_path, rows):
    d = tmp_path / "request-log"
    d.mkdir()
    (d / "requests-20261001-x-1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def frames():
    ratings = pd.DataFrame({"timestamp": pd.to_datetime(["2026-10-01T10:30:00"]),
                            "user_id": ["2"], "movie_id": ["heat+1995"], "rating": [8]})
    watches = pd.DataFrame({"timestamp": pd.to_datetime(["2026-10-01T10:10:00", "2026-10-01T10:05:00",
                                                         "2026-10-01T12:00:00", "2026-10-01T09:00:00"]),
                            "user_id": ["1", "1", "3", "4"],
                            "movie_id": ["heat+1995", "ronin+1998", "heat+1995", "heat+1995"]})
    return ratings, watches


REQUESTS = [  # what we served (naive UTC like the real log, with an offset suffix)
    {"ts": "2026-10-01T10:00:00.000+00:00", "user_id": "1", "recs": ["heat+1995", "alien+1979"]},
    {"ts": "2026-10-01T10:00:00.000+00:00", "user_id": "2", "recs": ["heat+1995"]},
    {"ts": "2026-10-01T10:00:00.000+00:00", "user_id": "3", "recs": ["heat+1995"]},
    {"ts": "2026-10-01T10:00:00.000+00:00", "user_id": "4", "recs": ["heat+1995"]},
]


def test_only_interactions_started_within_60_min_after_our_recommendation_are_attributed(tmp_path):
    ratings, watches = frames()
    pairs, info = feedback.attributed_pairs(ratings, watches, str(log_dir(tmp_path, REQUESTS)))
    # 1/heat: watched 10 min after we recommended it -> ours. 2/heat: rated 30 min after -> ours.
    # 1/ronin: never recommended. 3/heat: 2 h later -> organic. 4/heat: watched BEFORE -> organic.
    assert pairs == {("1", "heat+1995"), ("2", "heat+1995")}
    assert info["pairs"] == 5 and info["attributed"] == 2 and info["share"] == 0.4


def test_without_a_request_log_or_when_disabled_the_prior_is_unchanged(tmp_path, monkeypatch):
    ratings, watches = frames()
    monkeypatch.delenv("TEAM24_REQUEST_LOG_DIR", raising=False)
    pairs, info = feedback.organic_popularity(ratings, watches)
    assert pairs == set() and info["enabled"] is False and "no request log" in info["reason"]
    monkeypatch.setenv("TEAM24_REQUEST_LOG_DIR", str(log_dir(tmp_path, REQUESTS)))
    monkeypatch.setenv("TEAM24_ORGANIC_POPULARITY", "0")
    pairs, info = feedback.organic_popularity(ratings, watches)
    assert pairs == set() and info["enabled"] is False
    monkeypatch.setenv("TEAM24_ORGANIC_POPULARITY", "1")
    pairs, info = feedback.organic_popularity(ratings, watches)
    assert info["enabled"] and len(pairs) == 2


def test_model_b_popularity_and_cold_start_counts_skip_attributed_pairs():
    from models.model_b.content_based import ContentBasedRecommender
    watches = [("1", "heat+1995", 40.0), ("2", "heat+1995", 40.0), ("3", "ronin+1998", 40.0)]
    plain = ContentBasedRecommender.popularity_counts([], watches)
    organic = ContentBasedRecommender.popularity_counts([], watches,
                                                        exclude={("1", "heat+1995"), ("2", "heat+1995")})
    assert plain["heat+1995"] == 2 and organic["heat+1995"] == 0 and organic["ronin+1998"] == 1
    counts, n = training_counts({"ratings": [], "watches": watches,
                                 "rec_attributed": {("1", "heat+1995")}})
    assert counts["heat+1995"] == 1 and n == 2


def test_split_records_attributed_pairs_for_training_and_tuning(data_dir, tmp_path, monkeypatch):
    rows = [{"ts": "2026-10-01T09:59:00+00:00", "user_id": "3", "recs": ["heat+1995"]},
            {"ts": "2026-10-01T10:04:00+00:00", "user_id": "2", "recs": ["shrek+2001"]}]
    monkeypatch.setenv("TEAM24_REQUEST_LOG_DIR", str(log_dir(tmp_path, rows)))
    meta = split()
    proc = data_dir / "processed"
    train = pickle.load(open(proc / "train_data.pkl", "rb"))
    assert {("3", "heat+1995"), ("2", "shrek+2001")} <= train["rec_attributed"]
    assert pickle.load(open(proc / "rec_attributed.pkl", "rb")) == train["rec_attributed"]
    assert meta["organic_popularity"]["enabled"] and meta["organic_popularity"]["attributed"] >= 2


def test_tuning_uses_the_splits_attributed_pairs(data_dir, tmp_path, monkeypatch):
    from pipeline import tune
    rows = [{"ts": "2026-10-01T09:59:00+00:00", "user_id": "3", "recs": ["heat+1995"]}]
    monkeypatch.setenv("TEAM24_REQUEST_LOG_DIR", str(log_dir(tmp_path, rows)))
    split()
    seen = {}

    def fake_tune_b(fit, val, max_users):
        seen["attributed"] = fit.get("rec_attributed")
        return {"grid": [], "best": None, "selection": "x", "validation_users": 0}
    monkeypatch.setattr(tune, "tune_b", fake_tune_b)
    tune.tune("b", output=str(tmp_path / "t.json"))
    assert ("3", "heat+1995") in seen["attributed"]
