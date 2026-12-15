"""
Model C parts that do not need lightfm: profile features, metadata loading
from the configured data dir, and numpy inference + save/load on hand-built
embeddings. (Training is covered by test_model_c.py where lightfm exists.)
"""

import numpy as np
import scipy.sparse as sp

from models.model_c.hybrid_lightfm import (HybridLightFM, age_bucket, genres_in_text,
                                           profile_features)

VOCAB = {"animation", "comedy", "horror", "science fiction"}


def test_age_bucket():
    assert [age_bucket(a) for a in (5, 20, "30", 70, None, "x", -1)] == \
        ["<18", "18-24", "25-34", "55+", None, None, None]


def test_genres_in_text_with_aliases():
    assert genres_in_text("I love sci-fi and animated films", VOCAB) == \
        {"science fiction", "animation"}
    assert genres_in_text("", VOCAB) == set()


def test_profile_features():
    feats = profile_features({"age": 30, "gender": "F ", "occupation": "Writer",
                              "self_description_likes": "comedy, horror",
                              "self_description_dislikes": "horror"}, VOCAB)
    assert feats == ["age:25-34", "gender:f", "occ:writer", "like:comedy", "like:horror"]
    assert profile_features(None, VOCAB) == []


def test_loaders_use_config_data_dir(data_dir):
    m = HybridLightFM()
    genres = m._load_movie_genres()
    assert genres["alien+1979"] == ["horror", "science fiction"]
    m.genre_vocab = {g for gs in genres.values() for g in gs}
    profiles = m._load_profiles()
    assert "like:science fiction" in profiles["9"]


def toy_model():
    """Two items, two user features; folded arrays as train() would leave them."""
    m = HybridLightFM(pop_weight=0.0)
    m.movie_ids = ["a", "b", "c"]
    m.genre_vocab = {"comedy"}
    m.user_feature2idx = {"bias": 0, "like:comedy": 1}
    m.user_feature_emb = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    m.item_emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.0]], dtype=np.float32)
    m.item_bias = np.zeros(3, dtype=np.float32)
    m.train_users = {"1": 0}
    m.known_user_rows = sp.csr_matrix(np.array([[0.5, 0.5]], dtype=np.float32))
    m.user_seen = {0: {0}}
    m.profiles = {"2": ["like:comedy"]}
    m.popularity = np.array([0.0, 1.0, 0.5], dtype=np.float32)
    m.popular_movies = ["b", "c", "a"]
    return m


def test_recommend_paths_and_round_trip(tmp_path):
    m = toy_model()
    assert m.recommend("1", n=3) == ["c", "b"]          # seen item "a" excluded
    assert m.recommend("2", n=1) == ["a"]               # cold start from profile
    assert m.recommend("3", n=2) == ["b", "c"]          # popularity
    assert m.recommend_for_profile({"self_description_likes": "comedy"}, n=1) == ["a"]
    path = tmp_path / "c.pkl"
    m.save(str(path))
    m2 = HybridLightFM()
    m2.load(str(path))
    assert [m2.recommend(u) for u in "123"] == [m.recommend(u) for u in "123"]


def test_untrained_model_falls_back():
    m = HybridLightFM()
    assert m.recommend("1") == [] and m.recommend_for_profile({}) == []
