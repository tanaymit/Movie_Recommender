"""Shared offline metrics in evaluation/eval_harness.py."""

import pytest

from evaluation import eval_harness as h
from models.popularity import PopularityBaseline


class FixedModel:
    def __init__(self, lists, fail_for=()):
        self.lists = lists
        self.fail_for = set(fail_for)

    def recommend(self, user_id, n=20):
        if user_id in self.fail_for:
            raise RuntimeError("boom")
        return self.lists.get(user_id, [])[:n]


def test_relevant_items_single_rule():
    test = {"ratings": [("1", "a", 6.0), ("1", "b", 5.0), ("2", "c", 10.0)],
            "watches": [("3", "d", 30.0), ("3", "e", 29.0)]}
    assert h.relevant_items(test) == {"1": {"a"}, "2": {"c"}, "3": {"d"}}
    assert h.relevant_items({}) == {}


def test_metrics_basics():
    assert h.hit_rate_at_k(["a", "b"], {"b"}) == 1.0
    assert h.precision_at_k(["a", "b"], {"b"}) == 0.5
    assert h.precision_at_k([], {"b"}) == 0.0
    assert h.ndcg_at_k(["a"], {"a"}) == 1.0
    assert h.ndcg_at_k(["a", "a"], {"a", "b"}) < h.ndcg_at_k(["a", "b"], {"a", "b"})
    assert h.ndcg_at_k(["a"], set()) == 0.0
    assert h.dcg_at_k([1.0], 0) == 0.0


def test_segment_of_and_user_activity(toy_train):
    assert [h.segment_of(c) for c in (0, 1, 4, 5)] == ["cold_start", "light", "light", "heavy"]
    act = h.user_activity(toy_train)
    assert act["3"] == 2 and act["6"] == 1


def test_evaluate_segments_counts_failures_as_misses():
    relevant = {"cold": {"a"}, "light": {"a"}, "heavy": {"b"}}
    activity = {"light": 2, "heavy": 9}
    model = FixedModel({"cold": ["a"], "heavy": ["b"]}, fail_for={"light"})
    seg = h.evaluate_segments(model, relevant, activity)
    assert seg["cold_start"] == {"ndcg@20": 1.0, "hit_rate@20": 1.0, "num_users": 1}
    assert seg["light"]["hit_rate@20"] == 0.0
    assert seg["heavy"]["num_users"] == 1


def test_personalization():
    assert h.personalization([{"a"}, {"a"}]) == 0.0
    assert h.personalization([{"a"}, {"b"}]) == 1.0
    assert h.personalization([{"a"}, set()]) == 0.0   # fewer than two non-empty lists


def test_beyond_accuracy():
    model = FixedModel({"1": ["a", "b"], "2": ["c"]}, fail_for={"3"})
    out = h.measure_beyond_accuracy(model, ["1", "2", "3"], catalog_size=6)
    assert out["coverage@20"] == 0.5 and out["distinct_items_recommended"] == 3
    assert out["personalization"] == 1.0
    assert h.measure_beyond_accuracy(model, [], 0)["coverage@20"] == 0.0


def test_accuracy_training_inference_size(toy_train, tmp_path, capsys):
    m = PopularityBaseline()
    train = h.measure_training_cost(m, toy_train, num_runs=2)
    assert train["num_runs"] == 2
    acc = h.evaluate_accuracy(m, {"ratings": [("1", "toy+story+1995", 9.0), ("2", "x", 2.0)]})
    assert acc["num_users_evaluated"] == 1 and acc["hit_rate@20"] == 1.0
    inf = h.measure_inference_cost(FixedModel({}, fail_for={"1"}), ["1", "2"])
    assert inf["num_requests"] == 2
    size = h.measure_model_size(m, str(tmp_path / "m.pkl"))
    assert size["model_size_bytes"] > 0


def test_model_interface_is_abstract():
    with pytest.raises(TypeError):
        h.ModelInterface()
