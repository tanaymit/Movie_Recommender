"""Temporal-boundary regression tests for the M1 cold-start snapshot scripts.

They need zstandard and orjson (requirements-experiments.txt); skipped where those are missing.
"""
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from contextlib import redirect_stdout
import io
from types import SimpleNamespace

import pytest

zstandard = pytest.importorskip("zstandard")
pytest.importorskip("orjson")

from scripts.prepare_cold_start_snapshot import scan, window_for
from scripts.evaluate_cold_start import cold_outcomes, training_counts
from scripts.train_cold_start import train
from scripts.evaluate_team_cold_start import evaluate


class TemporalDataTests(unittest.TestCase):
    def test_watch_split_before_aggregation_and_duplicate_minutes(self):
        events = [
            "2026-09-22T23:59:59,1,GET /data/m/film/0.mpg",
            "2026-09-23T00:00:00,1,GET /data/m/film/1.mpg",
            "2026-09-23T00:00:01,1,GET /data/m/film/1.mpg",
            "2026-09-23T00:00:02,2,GET /rate/film=1",
            "2026-09-25T00:00:00,3,GET /rate/film=10",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"ids").mkdir()
            (root/"ids/movies-unique.txt").write_text("film\n")
            payload = b"".join((json.dumps([i,0,event,None])+"\n").encode() for i,event in enumerate(events))
            (root/"events.zst").write_bytes(zstandard.ZstdCompressor().compress(payload))
            path = scan((0, str(root), ["events.zst"], str(root), "2026-09-23T00:00:00", "2026-09-25T00:00:00"))
            with open(path,"rb") as f:
                windows, counts = pickle.load(f)
            pair = 1 << 16
            self.assertEqual(windows[0]["watches"][pair].bit_count(), 1)
            self.assertEqual(windows[1]["watches"][pair].bit_count(), 1)
            self.assertEqual(windows[1]["ratings"], set())
            self.assertIn(2, windows[1]["seen"])
            self.assertEqual(windows[2]["ratings"], {3 << 16})
            self.assertEqual(counts["records"], 5)

    def test_cold_membership_uses_all_prior_interactions_not_only_positives(self):
        history = [{"seen": {1}, "watches": {1<<16:1}, "ratings": set(), "rated_pairs":set()}]
        future = {"ratings": {1<<16,2<<16}, "watches": {3<<16:29, 4<<16:30}}
        self.assertEqual(cold_outcomes(history, future, ["film"]), {"2":{"film"}, "4":{"film"}})

    def test_popularity_deduplicates_ratings_watches_and_windows(self):
        first = {"watches":{1<<16:100}, "rated_pairs":{1<<16}}
        second = {"watches":{1<<16:50, 2<<16:10}, "rated_pairs":set()}
        self.assertEqual(training_counts([first,second], ["film"]), {"film":2})

    def test_exact_cutoffs_go_to_later_window(self):
        self.assertEqual(window_for("b", "b", "c"), 1)
        self.assertEqual(window_for("c", "b", "c"), 2)

    def test_team_training_and_evaluation_entrypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in [("train", {"ratings":[("1","film",2)]}),
                               ("test", {"ratings":[("1","film",9),("2","film",9)]})]:
                with (root/f"{name}.pkl").open("wb") as f:
                    pickle.dump(data,f)
            (root/"movies.jsonl").write_text(json.dumps({"id":"film","title":"Space Film","genres":[{"name":"Science Fiction"}],"overview":"Space exploration"})+"\n")
            (root/"users.jsonl").write_text(json.dumps({"user_id":2,"self_description_likes":"sci-fi"})+"\n")
            (root/"settings.json").write_text(json.dumps({"settings":{"weight":.25,"dislike_weight":.5,"use_titles":True,"popularity_transform":"linear"}}))
            with redirect_stdout(io.StringIO()):
                train(root/"train.pkl",root/"movies.jsonl",root/"settings.json",root/"model.pkl")
                evaluate(SimpleNamespace(train=root/"train.pkl",test=root/"test.pkl",model=root/"model.pkl",users=root/"users.jsonl",output=root/"result.json"))
            result = json.loads((root/"result.json").read_text())
            self.assertEqual(result["users"],1)  # Prior negative ratings also make a user warm.
            self.assertEqual(result["cold_start_ndcg20"],1)
            self.assertEqual(result["profile_cache_hits"],1)


if __name__ == "__main__":
    unittest.main()
