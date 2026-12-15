"""
Tests for Model C on a tiny synthetic dataset, so the model can be exercised
without any Kafka data.

Run: PYTHONPATH=. python3 -m pytest tests/test_model_c.py -q
"""

import json

import pytest

pytest.importorskip("lightfm")

from models.model_c.hybrid_lightfm import (  # noqa: E402
    HybridLightFM, age_bucket, genres_in_text, profile_features)

MOVIES = [
    {"id": "toy+story+1995", "genres": [{"name": "Animation"}, {"name": "Comedy"}]},
    {"id": "shrek+2001", "genres": [{"name": "Animation"}, {"name": "Comedy"}]},
    {"id": "alien+1979", "genres": [{"name": "Horror"}, {"name": "Science Fiction"}]},
    {"id": "the+thing+1982", "genres": [{"name": "Horror"}, {"name": "Science Fiction"}]},
    {"id": "heat+1995", "genres": [{"name": "Action"}, {"name": "Crime"}]},
    {"id": "ronin+1998", "genres": [{"name": "Action"}, {"name": "Crime"}]},
]

KIDS = ["toy+story+1995", "shrek+2001"]
SCARY = ["alien+1979", "the+thing+1982"]


def make_users():
    users = []
    for i in range(40):
        likes_kids = i % 2 == 0
        users.append({
            "user_id": i, "age": 20 + i % 30, "gender": "M" if i % 3 else "F",
            "occupation": "student",
            "self_description_likes": "I like animation, comedy." if likes_kids
            else "I like horror and sci-fi.",
            "self_description_dislikes": "Not horror." if likes_kids else "",
        })
    return users


def make_train_data():
    ratings, watches = [], []
    for u in make_users():
        uid = str(u["user_id"])
        group = KIDS if u["user_id"] % 2 == 0 else SCARY
        movie = group[(u["user_id"] // 2) % 2]
        watches.append((uid, movie, 90.0))
        ratings.append((uid, movie, 9.0))
        watches.append((uid, "heat+1995", 10.0))
    return {"ratings": ratings, "watches": watches}


@pytest.fixture
def data_files(tmp_path):
    movies = tmp_path / "movies.jsonl"
    users = tmp_path / "users.jsonl"
    movies.write_text("\n".join(json.dumps(m) for m in MOVIES))
    users.write_text("\n".join(json.dumps(u) for u in make_users()))
    return str(movies), str(users)


@pytest.fixture
def trained(data_files):
    movies, users = data_files
    model = HybridLightFM(no_components=8, epochs=30, pop_weight=0.0,
                          num_threads=1, movies_path=movies, users_path=users)
    model.train(make_train_data())
    return model


def test_age_bucket():
    assert age_bucket(17) == "<18"
    assert age_bucket("30") == "25-34"
    assert age_bucket(None) is None
    assert age_bucket("abc") is None


def test_genres_in_text_handles_aliases_and_word_boundaries():
    vocab = {"science fiction", "horror", "war", "comedy"}
    assert genres_in_text("I like Sci-Fi and HORROR.", vocab) == {"science fiction", "horror"}
    # "award" must not count as "war".
    assert genres_in_text("I like award winners", vocab) == set()
    assert genres_in_text(None, vocab) == set()


def test_profile_features_likes_win_over_dislikes():
    feats = profile_features(
        {"age": 27, "gender": "M", "occupation": "Artist",
         "self_description_likes": "comedy", "self_description_dislikes": "comedy, horror"},
        {"comedy", "horror"})
    assert feats == ["age:25-34", "gender:m", "occ:artist", "like:comedy", "dislike:horror"]


def test_known_user_gets_n_unseen_recommendations(trained):
    recs = trained.recommend("0", n=3)
    assert len(recs) == 3
    assert len(set(recs)) == 3
    assert "toy+story+1995" not in recs     # already watched
    assert "heat+1995" not in recs


def test_cold_start_uses_profile(trained):
    # Brand-new user who describes kids' taste: animation should outrank horror.
    recs = trained.recommend_for_profile(
        {"age": 22, "self_description_likes": "animation and comedy please"}, n=6)
    assert recs.index("shrek+2001") < recs.index("alien+1979")


def test_unknown_user_without_profile_falls_back_to_popularity(trained):
    assert trained.recommend("999999", n=3) == trained.popular_movies[:3]


def test_untrained_model_returns_popularity_without_crashing():
    assert HybridLightFM().recommend("1") == []


def test_save_load_roundtrip(trained, tmp_path):
    path = str(tmp_path / "model_c.pkl")
    trained.save(path)
    loaded = HybridLightFM()
    loaded.load(path)
    assert loaded.recommend("1", n=4) == trained.recommend("1", n=4)
    assert loaded.recommend("999999", n=4) == trained.recommend("999999", n=4)
