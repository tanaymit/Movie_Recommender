"""Time-based split (pipeline/split.py). Regression tests for C2."""

import json
import os
import pickle

import pandas as pd
import pytest

from pipeline import split as psplit
from pipeline.data import load_ratings, load_watches
from tests.conftest import CUTOFF


@pytest.fixture
def frames(data_dir):
    return load_ratings(), load_watches()


def test_cutoff_is_rating_quantile(frames):
    ratings, _ = frames
    assert psplit.temporal_cutoff(ratings, 0.2) == pd.Timestamp(CUTOFF)


def test_cutoff_rejects_empty_and_bad_ratio(frames):
    ratings, _ = frames
    with pytest.raises(ValueError):
        psplit.temporal_cutoff(ratings.iloc[:0])
    with pytest.raises(ValueError):
        psplit.temporal_cutoff(ratings, 1.5)


def test_unseen_rule_contents(frames):
    train, test, info = psplit.make_split(*frames, test_ratio=0.2, rule="unseen")
    assert len(train["ratings"]) == 8
    # Pre-cutoff minutes only; the post-cutoff session of user 1 is excluded.
    assert sorted(train["watches"]) == [("2", "shrek+2001", 5.0), ("3", "heat+1995", 40.0),
                                        ("5", "ronin+1998", 3.0)]
    assert test == {"ratings": [("3", "alien+1979", 9.0)], "watches": []}
    assert info["cutoff_time"] == CUTOFF
    assert info["test_rule"] == "unseen"
    assert info["test_ratings_before_drop"] == 3
    assert info["test_ratings_dropped"] == 2
    assert info["watch_events_excluded"] == 50


def test_m1_rule_contents(frames):
    """m1 (default) is the M1 split: only re-ratings leave test; train loses the watch."""
    train, test, info = psplit.make_split(*frames, test_ratio=0.2)
    assert info["test_rule"] == "m1"
    assert len(train["ratings"]) == 8
    # (2, shrek) is rated in test, so its pre-cutoff watch is removed from TRAIN.
    assert sorted(train["watches"]) == [("3", "heat+1995", 40.0), ("5", "ronin+1998", 3.0)]
    assert sorted(test["ratings"]) == [("2", "shrek+2001", 10.0), ("3", "alien+1979", 9.0)]
    assert info["test_ratings_dropped"] == 1


def test_meta_records_counts_for_both_rules(frames):
    for rule in psplit.TEST_RULES:
        _, _, info = psplit.make_split(*frames, rule=rule)
        assert info["rules"] == {
            "m1": {"test_ratings_dropped_already_rated": 1, "test_ratings_kept": 2,
                   "train_watch_pairs_dropped_rated_in_test": 1},
            "unseen": {"test_ratings_dropped_already_rated": 1,
                       "test_ratings_dropped_already_watched": 1, "test_ratings_kept": 1,
                       "train_watch_pairs_dropped_rated_in_test": 0},
        }


def test_unknown_rule_rejected(frames):
    with pytest.raises(ValueError):
        psplit.make_split(*frames, rule="other")


@pytest.mark.parametrize("rule", psplit.TEST_RULES)
def test_cutoff_boundary_goes_to_test(frames, rule):
    """A rating exactly at the cutoff is held out, never trained on."""
    ratings, watches = frames
    train, test, _ = psplit.make_split(ratings, watches, cutoff="2026-10-01T10:07:00", rule=rule)
    assert ("4", "toy+story+1995", 9.0) not in train["ratings"]
    assert ("4", "toy+story+1995", 9.0) in test["ratings"]


def without_test_period(frames):
    ratings, watches = frames
    cutoff = psplit.temporal_cutoff(ratings)
    return ratings[ratings["timestamp"] < cutoff], watches, cutoff


def test_unseen_training_data_independent_of_test_ratings(frames):
    """unseen: dropping every test-period rating must not change the training set."""
    full_train, _, _ = psplit.make_split(*frames, rule="unseen")
    pre_only, watches, cutoff = without_test_period(frames)
    no_test_train, no_test_test, _ = psplit.make_split(pre_only, watches, cutoff=cutoff,
                                                       rule="unseen")
    assert full_train == no_test_train
    assert no_test_test["ratings"] == []
    assert ("2", "shrek+2001", 5.0) in full_train["watches"]


def test_m1_training_data_depends_on_test_ratings(frames):
    """m1: documents the known trade-off -- train changes with the test labels."""
    full_train, _, _ = psplit.make_split(*frames, rule="m1")
    pre_only, watches, cutoff = without_test_period(frames)
    no_test_train, _, _ = psplit.make_split(pre_only, watches, cutoff=cutoff, rule="m1")
    assert ("2", "shrek+2001", 5.0) not in full_train["watches"]
    assert ("2", "shrek+2001", 5.0) in no_test_train["watches"]


def seen_before(frames, cutoff, rated=True, watched=True):
    ratings, watches = frames
    out = set()
    if rated:
        pre = ratings[ratings.timestamp < cutoff]
        out |= set(zip(pre.user_id, pre.movie_id))
    if watched:
        pre = watches[watches.timestamp < cutoff]
        out |= set(zip(pre.user_id, pre.movie_id))
    return out


def test_unseen_no_test_pair_seen_before_cutoff(frames):
    """unseen: every held-out pair is new to the user as of the cutoff."""
    _, test, info = psplit.make_split(*frames, rule="unseen")
    before = seen_before(frames, pd.Timestamp(info["cutoff_time"]))
    assert not {(u, m) for u, m, _ in test["ratings"]} & before


def test_m1_no_test_pair_rated_before_cutoff(frames):
    """m1: no held-out pair was rated before the cutoff (watched-before pairs may stay)."""
    _, test, info = psplit.make_split(*frames, rule="m1")
    cutoff = pd.Timestamp(info["cutoff_time"])
    test_pairs = {(u, m) for u, m, _ in test["ratings"]}
    assert not test_pairs & seen_before(frames, cutoff, watched=False)
    assert ("2", "shrek+2001") in test_pairs & seen_before(frames, cutoff, rated=False)


def test_leakage_check_catches_watch_and_rating_overlap():
    test = {"ratings": [("1", "a", 9.0)], "watches": []}
    with pytest.raises(psplit.LeakageError, match="watches"):
        psplit.check_no_leakage({"ratings": [], "watches": [("1", "a", 30.0)]}, test)
    with pytest.raises(psplit.LeakageError, match="ratings"):
        psplit.check_no_leakage({"ratings": [("1", "a", 2.0)], "watches": []}, test)
    assert psplit.check_no_leakage({"ratings": [("2", "a", 2.0)], "watches": []}, test)


@pytest.mark.parametrize("rule", psplit.TEST_RULES)
def test_split_without_watches(frames, rule):
    ratings, _ = frames
    train, test, _ = psplit.make_split(ratings, None, rule=rule)
    assert train["watches"] == []
    # Without watches only the re-rating is "already seen".
    assert ("2", "shrek+2001", 10.0) in test["ratings"]


def test_split_writes_outputs(data_dir):
    meta = psplit.split(rule="unseen")
    out = data_dir / "processed"
    for name in ("train_data.pkl", "test_data.pkl", "user_activity.pkl", "split_meta.json"):
        assert (out / name).exists()
    saved = json.loads((out / "split_meta.json").read_text())
    assert saved == meta
    assert meta["evaluable_test_users"] == 1
    assert meta["segments"] == {"cold_start": 0, "light": 1, "heavy": 0}  # user 3: 2 ratings + 1 watch
    with open(out / "user_activity.pkl", "rb") as f:
        assert pickle.load(f)["3"] == 2  # heat (rating + watch) and ronin
    train, test, meta2 = psplit.load_split()
    assert meta2 == meta and len(train["ratings"]) == 8
    assert psplit.split()["test_rule"] == "m1"          # the default


def test_split_since_filters_old_events(data_dir):
    meta = psplit.split(since="2026-10-01T10:04:00")
    assert meta["since"] == "2026-10-01T10:04:00"
    assert meta["train_ratings"] + meta["test_ratings"] + meta["test_ratings_dropped"] == 7


def test_split_cli(data_dir):
    psplit.main(["--test-ratio", "0.2", "--test-rule", "unseen"])
    assert os.path.exists(data_dir / "processed" / "train_data.pkl")
    meta = json.loads((data_dir / "processed" / "split_meta.json").read_text())
    assert meta["test_rule"] == "unseen"


def test_split_survives_corrupt_raw_rows(data_dir):
    with open(data_dir / "raw" / "ratings.csv", "a") as f:
        f.write("2026-13-45T99:99:99,7,heat+1995,9\n")
    with open(data_dir / "raw" / "watches.csv", "a") as f:
        f.write("garbage,7,heat+1995,1\n")
    meta = psplit.split()
    assert meta["train_ratings"] == 8 and meta["cutoff_time"] == CUTOFF
