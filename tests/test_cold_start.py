import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import ndcg_score

from evaluation.eval_harness import ndcg_at_k, evaluate_accuracy, compare_models, print_comparison_table
from models.cold_start import ColdStartRecommender, read_profiles
from serving.app import create_app
from serving.config import ServingConfig
from serving.user_profiles import ProfileStore, http_fetcher
from serving import model_loader


def fixture_model():
    movies = [dict(id=f"movie{i}+2000", title=f"Distinct Movie {i}", original_title=f"Distinct Movie {i}",
                   genres=[{"name": "Science Fiction" if i % 2 else "Horror"}],
                   overview="Spaceships exploring alien planets" if i % 2 else "Haunted houses and ghosts")
              for i in range(30)]
    return ColdStartRecommender(weight=1).fit(movies, {m["id"]: 30-i for i, m in enumerate(movies)})


class MetricsTests(unittest.TestCase):
    def test_missing_relevant_item_does_not_get_perfect_score(self):
        expected = 1 / (1 + 1/np.log2(3))
        self.assertAlmostEqual(ndcg_at_k(["a", "x"], {"a", "b"}, 2), expected)

    def test_matches_independent_sklearn_for_full_catalog(self):
        rng = np.random.default_rng(24)
        for _ in range(30):
            labels = rng.integers(0, 2, 30)
            scores = rng.random(30)
            recommended = np.argsort(-scores).tolist()
            relevant = set(np.flatnonzero(labels).tolist())
            self.assertAlmostEqual(ndcg_at_k(recommended, relevant, 20), ndcg_score([labels], [scores], k=20))

    def test_empty_duplicate_and_invalid_cutoff(self):
        self.assertEqual(ndcg_at_k([], {"a"}), 0)
        self.assertEqual(ndcg_at_k(["a"], set()), 0)
        self.assertEqual(ndcg_at_k(["a"], {"a"}, 0), 0)
        self.assertEqual(ndcg_at_k(["a"], {"a"}, -1), 0)
        self.assertEqual(ndcg_at_k(["a", "a"], {"a"}, 2), 1)

    def test_metric_key_matches_k(self):
        class Model:
            def recommend(self, uid, n):
                return ["a"]
        result = evaluate_accuracy(Model(), {"ratings": [("1", "a", 9)]}, k=5)
        self.assertEqual(result["ndcg@5"], 1)
        self.assertNotIn("ndcg@20", result)

    def test_comparison_pipeline_accepts_nondefault_cutoff(self):
        class Model:
            def name(self):
                return "Fixture"
            def train(self, data):
                pass
            def recommend(self, uid, n):
                return ["a", "x"][:n]
            def save(self, path):
                Path(path).write_text("fixture")
        data = {"ratings": [("1", "a", 9), ("1", "b", 9)]}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(output):
            result = compare_models([Model()], data, data, model_dir=tmp, k=2)
            print_comparison_table(result, k=2)
        self.assertAlmostEqual(result["Fixture"]["accuracy"]["ndcg@2"], 0.6131471927654584)
        self.assertIn("NDCG@2", output.getvalue())
        self.assertNotIn("NDCG@20", output.getvalue())


class ColdModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fixture_model()

    def test_preferences_and_dislikes_shift_ranking(self):
        recs = self.model.recommend({"self_description_likes": "sci-fi", "self_description_dislikes": "horror"}, 5)
        self.assertTrue(all(int(mid.split("+")[0][5:]) % 2 == 1 for mid in recs))

    def test_empty_or_bad_descriptions_use_popularity(self):
        baseline = self.model.recommend()
        self.assertEqual(self.model.recommend({"self_description_likes": 37}), baseline)
        self.assertEqual(self.model.recommend({"self_description_likes": "qzxqzx"}), baseline)
        self.assertEqual(self.model.recommend(n=0), [])
        self.assertEqual(len(set(self.model.recommend(n=100))), 30)

    def test_exact_titles_and_boundaries(self):
        expected = self.model.movie2idx["movie1+2000"]
        self.assertEqual(self.model.match_titles("I liked Distinct Movie 1."), [expected])
        self.assertEqual(self.model.match_titles("Distinct Movie 100 is unknown"), [])

    def test_negated_likes_are_not_positive_genre_evidence(self):
        prefs = self.model.genre_preferences("not into horror")
        self.assertEqual(prefs[self.model.genre_names.index("Horror")], 0)

    def test_save_load_roundtrip(self):
        profile = {"self_description_likes": "Distinct Movie 1 and adventure"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pkl"
            self.model.save(path)
            self.assertEqual(ColdStartRecommender.load(path).recommend(profile), self.model.recommend(profile))

    def test_profile_loader_handles_flat_and_wrapped_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"users.jsonl"
            path.write_text(json.dumps({"user_id":1})+"\n"+json.dumps({"data":{"user_id":2,"self_description_likes":"sci-fi"}})+"\n")
            self.assertEqual(set(read_profiles(path)), {"1", "2"})


class ProfileTests(unittest.TestCase):
    def test_cache_miss_fetch_then_hit_and_wrong_user_rejected(self):
        calls = []
        def fetch(uid):
            calls.append(uid)
            return {"user_id": uid, "self_description_likes": "science fiction"}
        store = ProfileStore(fetcher=fetch)
        self.addCleanup(store.close)
        self.assertEqual(store.get("42")["user_id"], "42")
        self.assertEqual(store.get("42")["user_id"], "42")
        self.assertEqual(calls, ["42"])
        bad = ProfileStore(fetcher=lambda uid: {"user_id": "999"})
        self.addCleanup(bad.close)
        self.assertIsNone(bad.get("42"))

    def test_stalled_fetch_bounded_and_single_flight(self):
        release = threading.Event()
        calls = []
        def fetch(uid):
            calls.append(uid)
            release.wait(2)
            return {"user_id": uid}
        store = ProfileStore(fetcher=fetch, workers=1, wait_seconds=.01)
        self.addCleanup(store.close)
        self.addCleanup(release.set)
        start = time.perf_counter()
        self.assertIsNone(store.get("1"))
        self.assertIsNone(store.get("1"))
        self.assertIsNone(store.get("2"))
        self.assertLess(time.perf_counter()-start, .15)
        self.assertEqual(calls, ["1"])
        self.assertEqual(len(store.inflight), 1)
        release.set()
        deadline = time.monotonic()+1
        while store.get("1") is None and time.monotonic() < deadline:
            time.sleep(.001)
        self.assertEqual(store.get("1")["user_id"], "1")

    def test_negative_cache_expires_and_lru_bounded(self):
        calls = []
        def fetch(uid):
            calls.append(uid)
            return None
        store = ProfileStore(fetcher=fetch, maxsize=2, negative_ttl=.01)
        self.addCleanup(store.close)
        store.get("1"); store.get("1")
        self.assertEqual(calls, ["1"])
        time.sleep(.02)
        store.get("1"); store.get("2"); store.get("3")
        self.assertEqual(calls, ["1", "1", "2", "3"])
        self.assertLessEqual(len(store.cache), 2)

    def test_malformed_ids_do_not_reach_network(self):
        with patch("serving.user_profiles.http.client.HTTPConnection") as request:
            fetch = http_fetcher("http://127.0.0.1")
            for uid in ["../secrets", "1?x=2", "１", "9"*21]:
                self.assertIsNone(fetch(uid))
            request.assert_not_called()

    def test_network_failure_is_cached_without_exception(self):
        def fail(uid):
            raise OSError("unavailable")
        store = ProfileStore(fetcher=fail)
        self.addCleanup(store.close)
        self.assertIsNone(store.get("123"))


class ServingTests(unittest.TestCase):
    """
    Cold-start routing through the real app factory.

    The previous version of this test patched module-level
    model_loader._MODEL/_COLD_MODEL/_PROFILES and then asserted against an app
    built with REC_MODEL=pop and cold start disabled. create_app() stores its
    own Recommender, so the patch never reached the app and the HTTP half was
    really asserting the popularity baseline's format. Build the Recommender
    and inject it instead, which is what create_app() is for.
    """

    def make_stack(self):
        class Warm:
            user2idx = {"1": 0}

            def recommend(self, uid, n):
                return [f"warm{i}" for i in range(n)]

        cold = fixture_model()
        store = ProfileStore(initial={"2": {"user_id": 2,
                                            "self_description_likes": "science fiction"}})
        self.addCleanup(store.close)
        recommender = model_loader.Recommender(Warm(), "warm", cold_model=cold, profiles=store)
        return recommender, cold, store

    def test_known_user_keeps_the_warm_model(self):
        recommender, _, _ = self.make_stack()
        self.assertEqual(recommender.recommend("1")[0], "warm0")

    def test_cold_user_is_ranked_from_their_profile(self):
        recommender, cold, store = self.make_stack()
        self.assertEqual(recommender.recommend("2"), cold.recommend(store.get("2")))

    def test_cold_user_without_a_profile_gets_the_unconditioned_list(self):
        recommender, cold, _ = self.make_stack()
        self.assertEqual(recommender.recommend("999"), cold.recommend())

    def test_http_serves_the_cold_start_list_in_the_required_format(self):
        recommender, cold, store = self.make_stack()
        app = create_app(recommender=recommender, config=ServingConfig())
        with app.test_client() as client:
            response = client.get("/recommend/2")
            body = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        # The body really is the cold-start ranking, not a fallback list.
        self.assertEqual(body.split(","), cold.recommend(store.get("2")))
        self.assertEqual(len(body.split(",")), 20)
        self.assertEqual(len(set(body.split(","))), 20)
        self.assertFalse(any(c.isspace() for c in body))


if __name__ == "__main__":
    unittest.main()
