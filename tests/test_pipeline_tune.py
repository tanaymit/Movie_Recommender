"""Validation split and tuning sweeps (pipeline/tune.py). Regression tests for C1 and C3."""

import json
import os

import pandas as pd
import pytest

from evaluation.eval_harness import relevant_items
from pipeline import tune
from pipeline.data import load_ratings, load_watches
from pipeline.split import make_split
from tests.conftest import CUTOFF


class StubModel:
    """Records what it was trained on; recommends a fixed list."""

    def __init__(self, user_identity=True, recs=("alien+1979", "heat+1995")):
        self.user_identity = user_identity
        self.pop_weight = 0.0
        self.recs = list(recs)
        self.movie_ids = ["alien+1979", "heat+1995", "ronin+1998", "x", "y"]
        self.trained_on = None

    def train(self, data):
        self.trained_on = data

    def recommend(self, user_id, n=20):
        # Higher pop_weight -> less personalized, so the sweep has something to choose.
        return self.recs[:n] if self.pop_weight >= 1 else [f"{user_id}-only"] + self.recs[:n - 1]


def test_inner_split_uses_aggregated_watches_from_raw(data_dir):
    """C1: raw per-minute rows (no minutes_watched column) must not crash tuning."""
    fit, val, info = tune.build_inner_split(load_ratings(), load_watches(), CUTOFF)
    assert info["training_window_cutoff"] == str(pd.Timestamp(CUTOFF))
    # Only pre-validation-cutoff watch minutes, aggregated per pair.
    for _, _, minutes in fit["watches"]:
        assert minutes == int(minutes) and minutes > 0
    assert all(isinstance(t[2], float) for t in fit["watches"])


def test_inner_split_never_sees_test_period(data_dir):
    ratings, watches = load_ratings(), load_watches()
    fit, val, _ = tune.build_inner_split(ratings, watches, CUTOFF)
    test_pairs = {("3", "alien+1979"), ("1", "alien+1979")}  # test-period ratings
    fit_pairs = {(u, m) for k in ("ratings", "watches") for u, m, _ in fit[k]}
    assert ("1", "alien+1979") in fit_pairs            # its pre-cutoff rating is fine
    assert ("3", "alien+1979") not in fit_pairs
    assert not any(m == "heat+1995" and u == "1" for u, m, _ in fit["watches"])  # post-cutoff watch
    assert not set((u, m) for u in val for m in val[u]) & test_pairs


@pytest.mark.parametrize("rule,expected", [
    ("unseen", {"4": {"f"}}),
    ("m1", {"3": {"e"}, "4": {"f"}}),     # m1 keeps a pair that was only watched before
])
def test_validation_relevance_matches_test_rule(rule, expected):
    """C3: long watches are not positives, low ratings are not; the split's test rule applies."""
    def ts(minute):
        return pd.Timestamp("2026-10-01T10:00:00") + pd.Timedelta(minutes=minute)

    ratings = pd.DataFrame({
        "timestamp": [ts(i) for i in (0, 1, 2, 3, 4, 4)],
        "user_id": ["1", "1", "2", "2", "3", "4"],
        "movie_id": ["a", "b", "c", "d", "e", "f"],
        "rating": [9, 8, 9, 3, 6, 9],
    })
    watches = pd.DataFrame({
        "timestamp": [ts(4.5)] * 40 + [ts(1)],
        "user_id": ["2"] * 40 + ["3"],
        "movie_id": ["z"] * 40 + ["e"],
        "minute_segment": list(range(40)) + [0],
    })
    fit, val, _ = tune.build_inner_split(ratings, watches, ts(10), ratio=0.6, rule=rule)
    # Validation window (from minute 3): (2,d,3), (3,e,6), (4,f,9) and user 2's 40-min watch.
    # d is a low rating, the watch is not a rating; e was watched before the
    # validation cutoff, which only the unseen rule drops.
    assert dict(val) == expected
    _, val_data, _ = make_split(ratings[ratings.timestamp < ts(10)], watches, test_ratio=0.4,
                                rule=rule)
    assert relevant_items(val_data) == val


def test_score_metrics():
    m = StubModel()
    m.pop_weight = 1
    val = {"1": {"alien+1979"}, "2": {"ronin+1998"}}
    s = tune.score(m, ["1", "2"], val)
    assert 0 < s["ndcg@20"] < 1
    assert s["coverage@20"] == 2 / 5
    assert s["personalization"] == 0.0


def test_tune_b_picks_best_ndcg():
    model = StubModel()
    val = {"1": {"alien+1979"}, "2": {"alien+1979"}}
    result = tune.tune_b({"ratings": [], "watches": []}, val, weights=[0.0, 1.0], model=model,
                         min_personalization=0.0)
    assert model.trained_on == {"ratings": [], "watches": []}
    assert [r["pop_weight"] for r in result["grid"]] == [0.0, 1.0]
    assert result["best"]["pop_weight"] == 1.0
    assert result["validation_users"] == 2


def test_tune_b_enforces_personalization_floor():
    """Item 5: B used to pick the most popular-heavy weight (personalization 0.06)."""
    model = StubModel()
    val = {"1": {"alien+1979"}, "2": {"alien+1979"}}
    result = tune.tune_b({"ratings": [], "watches": []}, val, weights=[0.0, 1.0], model=model,
                         min_personalization=0.3)
    # 1.0 has the best NDCG but zero personalization, so it is rejected.
    assert result["best"]["pop_weight"] == 0.0
    assert "personalization >= 0.3" in result["selection"]
    none = tune.tune_b({"ratings": [], "watches": []}, val, weights=[1.0], model=StubModel())
    assert none["best"] is None


def test_tune_c_enforces_personalization_floor():
    val = {"1": {"alien+1979"}, "2": {"alien+1979"}}
    result = tune.tune_c({"ratings": [], "watches": []}, val, pop_weights=[0.0, 1.0],
                         min_personalization=0.3, model_factory=StubModel)
    assert len(result["grid"]) == 4
    # pop_weight 1.0 has the best NDCG but zero personalization, so it is rejected.
    assert result["best"]["pop_weight"] == 0.0
    none = tune.tune_c({"ratings": [], "watches": []}, val, pop_weights=[1.0],
                       min_personalization=0.3, model_factory=StubModel)
    assert none["best"] is None


def test_tune_writes_results_json(data_dir, tmp_path, monkeypatch):
    from pipeline import split
    split.split(rule="unseen")
    monkeypatch.setattr(tune, "tune_b", lambda fit, val, max_users: {
        "grid": [], "best": {"pop_weight": 1.0}, "validation_users": len(val)})
    out = tmp_path / "tuning" / "b.json"
    tune.main(["--model", "b", "--output", str(out)])
    saved = json.loads(out.read_text())
    assert saved["model"] == "b"
    assert saved["split"]["training_window_cutoff"] == str(pd.Timestamp(CUTOFF))
    assert saved["best"] == {"pop_weight": 1.0}
    assert saved["split"]["test_rule"] == "unseen"      # read from split_meta


def test_tune_default_output_stays_in_scratch_data_dir(data_dir, monkeypatch):
    """Item 6: a TEAM24_DATA_DIR run must never write into committed evaluation/results."""
    from pipeline import config, split
    split.split()
    monkeypatch.setattr(tune, "tune_c", lambda fit, val, max_users: {"grid": [], "best": None})
    tune.tune("c")
    assert (data_dir / "results" / "tuning" / "c.json").exists()
    assert config.output_results_dir() != config.results_dir()


def test_output_results_dir_is_repo_only_for_repo_data(monkeypatch, tmp_path):
    from pipeline import config
    monkeypatch.delenv("TEAM24_DATA_DIR", raising=False)
    assert config.output_results_dir() == config.results_dir()
    monkeypatch.setenv("TEAM24_DATA_DIR", str(tmp_path))
    assert config.output_results_dir() == str(tmp_path / "results")


def test_tune_applies_split_since(data_dir, monkeypatch):
    """Item 6: tuning must see the same event window as the split."""
    from pipeline import split
    split.split(since="2026-10-01T10:04:00")
    seen = {}

    def fake_tune_b(fit, val, max_users):
        seen["fit"] = fit
        return {"grid": [], "best": None}

    monkeypatch.setattr(tune, "tune_b", fake_tune_b)
    result = tune.tune("b")
    assert result["split"]["since"] == "2026-10-01T10:04:00"
    users = {u for u, _, _ in seen["fit"]["ratings"]}
    assert "1" not in users and "2" not in users      # their ratings are before --since


def test_tune_real_model_b_on_fixture(data_dir):
    """End to end with the real Model B, to catch interface drift."""
    fit, val, _ = tune.build_inner_split(load_ratings(), load_watches(), CUTOFF, ratio=0.5)
    result = tune.tune_b(fit, val, weights=[0.0, 1.0])
    assert len(result["grid"]) == 2


class CatalogModel:
    """
    A model with many known users and a large catalog. Low pop_weight: each user
    gets their own 20 movies; high pop_weight: everyone gets nearly the same 20,
    which scores best on validation (the real 2026-11-28..30 failure).
    """

    def __init__(self, users=300):
        self.pop_weight = 0.0
        self.movie_ids = [f"m{i}+2000" for i in range(5000)]
        self.user2idx = {str(u): u for u in range(1, users + 1)}

    def train(self, data):
        pass

    def recommend(self, user_id, n=20):
        if self.pop_weight >= 4:
            return ["alien+1979"] + self.movie_ids[:n - 1]
        u = int(user_id)
        own = self.movie_ids[u * n: u * n + n - 1]
        return own[:1] + ["alien+1979"] + own[1:]   # the hit at rank 2: lower NDCG


def test_tune_b_rejects_weights_the_promotion_gate_would_refuse():
    """Nov 28-30: tuning chose pop_weight 4.0 and promotion refused it (36 distinct movies)."""
    val = {str(u): {"alien+1979"} for u in range(1, 301)}
    result = tune.tune_b({"ratings": [], "watches": []}, val, weights=[1.0, 4.0],
                         model=CatalogModel(), min_personalization=0.0)
    grid = {r["pop_weight"]: r for r in result["grid"]}
    # 4.0 has the better validation NDCG (hit at rank 1) and is rejected only on the gate.
    assert grid[4.0]["ndcg@20"] > grid[1.0]["ndcg@20"]
    assert grid[4.0]["gate_distinct"] < grid[4.0]["gate_min_distinct"] == 50
    assert grid[1.0]["gate_distinct"] >= 50
    assert result["best"]["pop_weight"] == 1.0
    assert "promotion gate" in result["selection"]


def test_tune_b_returns_none_when_no_weight_passes_the_gate():
    val = {str(u): {"alien+1979"} for u in range(1, 301)}
    result = tune.tune_b({"ratings": [], "watches": []}, val, weights=[4.0],
                         model=CatalogModel(), min_personalization=0.0)
    assert result["best"] is None


def test_gate_check_is_skipped_for_models_with_few_known_users():
    """Toy data: the promotion gate itself skips the check, so tuning must not reject on it."""
    assert tune.gate_measures(CatalogModel(users=5)) == {}
    assert tune.passes_gate({"pop_weight": 1.0})
