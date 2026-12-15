"""
Models A, B and the popularity baseline on toy data: at most n unique IDs,
known users get history-aware lists, save/load round trip.
(Model C has its own tests in test_model_c.py, skipped without lightfm.)
"""

import os

import pytest

from models import raw_data_path
from models.model_a.collaborative_filtering import CollaborativeFilteringALS
from models.model_b.content_based import ContentBasedRecommender
from models.popularity import PopularityBaseline


def check_list(recs, n=20):
    assert isinstance(recs, list) and len(recs) <= n
    assert len(set(recs)) == len(recs)
    assert all(isinstance(r, str) and r for r in recs)


def test_raw_data_path(monkeypatch, tmp_path):
    assert raw_data_path("/x/movies.jsonl", "movies.jsonl") == "/x/movies.jsonl"
    monkeypatch.setenv("TEAM24_DATA_DIR", str(tmp_path))
    assert raw_data_path(None, "users.jsonl") == str(tmp_path / "raw" / "users.jsonl")


def test_popularity(toy_train, tmp_path):
    m = PopularityBaseline()
    m.train(toy_train)
    assert m.recommend("anyone", n=2) == ["toy+story+1995", "alien+1979"]
    path = tmp_path / "p.pkl"
    m.save(str(path))
    m2 = PopularityBaseline()
    m2.load(str(path))
    assert m2.recommend("x") == m.recommend("x")


def test_model_b_reads_metadata_from_config_dir(data_dir, toy_train):
    m = ContentBasedRecommender()
    assert m.movies_path is None          # resolved at train time, not at construction
    m.train(toy_train)
    assert "toy+story+1995" in m.movie_ids
    assert "9" in m.user_text             # from <data>/raw/users.jsonl


def test_model_b_recommend_excludes_seen(data_dir, toy_train):
    m = ContentBasedRecommender()
    m.train(toy_train)
    recs = m.recommend("1", n=20)
    check_list(recs)
    assert not {"alien+1979", "the+thing+1982"} & set(recs)
    check_list(m.recommend("9", n=3), n=3)        # cold start from self-description
    assert m.recommend("unknown", n=2) == m.popular_movies[:2]


def test_model_b_explicit_paths_and_missing_files(tmp_path, toy_train):
    m = ContentBasedRecommender(movies_path=str(tmp_path / "none.jsonl"),
                                users_path=str(tmp_path / "none2.jsonl"))
    with pytest.warns(RuntimeWarning, match="WITHOUT movie metadata"):
        m.train(toy_train)
    check_list(m.recommend("1"))


def test_model_b_save_load_round_trip(data_dir, toy_train, tmp_path):
    m = ContentBasedRecommender(pop_weight=0.5)
    m.train(toy_train)
    path = tmp_path / "sub" / "b.pkl"
    m.save(str(path))
    m2 = ContentBasedRecommender()
    m2.load(str(path))
    assert m2.pop_weight == 0.5
    for uid in ("1", "3", "9", "unknown"):
        assert m2.recommend(uid) == m.recommend(uid)


def test_model_b_untrained_returns_empty():
    assert ContentBasedRecommender().recommend("1") == []


def test_model_a_train_recommend_round_trip(toy_train, tmp_path):
    m = CollaborativeFilteringALS(factors=4, iterations=2)
    m.train(toy_train)
    recs = m.recommend("1", n=5)
    check_list(recs, n=5)
    assert m.recommend("unknown", n=3) == m.popular_movies[:3]
    path = tmp_path / "a.pkl"
    m.save(str(path))
    m2 = CollaborativeFilteringALS()
    m2.load(str(path))
    assert m2.factors == 4
    check_list(m2.recommend("1", n=5), n=5)


def test_model_a_empty_training_data():
    m = CollaborativeFilteringALS()
    m.train({"ratings": [], "watches": []})
    assert m.recommend("1") == []


@pytest.mark.parametrize("cls", [PopularityBaseline, ContentBasedRecommender,
                                 CollaborativeFilteringALS])
def test_models_implement_interface(cls):
    from evaluation.eval_harness import ModelInterface
    assert issubclass(cls, ModelInterface)
    assert isinstance(cls().name(), str)


def test_models_do_not_need_pipeline_to_load(tmp_path, toy_train, monkeypatch):
    """Serving loads pickles without training; that path must not import pipeline."""
    m = PopularityBaseline()
    m.train(toy_train)
    m.save(str(tmp_path / "p.pkl"))
    import builtins
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith("pipeline"):
            raise ImportError("pipeline not installed in the serving image")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    b = ContentBasedRecommender()
    assert b.movies_path is None
    assert os.path.exists(tmp_path / "p.pkl")


# ------------------------------------------------- robustness of the loaders
# models/model_b reads movies.jsonl and users.jsonl line by line. Both files
# come from the course API via pipeline/fetch, so a truncated write or an
# unexpected record shape has to be skipped rather than kill training.

def write_lines(path, lines):
    path.write_text("".join(line + "\n" for line in lines))


def test_model_b_movie_text_skips_unusable_lines(tmp_path):
    movies = tmp_path / "movies.jsonl"
    write_lines(movies, [
        '{"id": "good+2000", "genres": [{"name": "Horror"}], "overview": "scary"}',
        "",                                      # blank line
        "   ",                                   # whitespace-only line
        '{"id": "truncated+2000", "genres": [',  # undecodable JSON
        '{"genres": [{"name": "Horror"}]}',      # no id
        '{"id": "", "overview": "empty id"}',    # falsy id
        '{"id": "nogenres+2000"}',               # no genres, no overview
        '{"id": "oddgenres+2000", "genres": ["Horror", {"name": "Comedy"}]}',
    ])
    texts = ContentBasedRecommender(movies_path=str(movies))._load_movie_text()

    assert "good+2000" in texts
    assert "Horror" in texts["good+2000"] and "scary" in texts["good+2000"]
    # Everything unusable is dropped, not raised on.
    assert "truncated+2000" not in texts and "" not in texts
    # A record with neither genres nor overview still gets an (empty) entry.
    assert texts["nogenres+2000"] == ""
    # A genre list holding bare strings keeps only the dict entries.
    assert texts["oddgenres+2000"].split() == ["Comedy"] * 3


def test_model_b_user_text_skips_unusable_lines(tmp_path):
    users = tmp_path / "users.jsonl"
    write_lines(users, [
        '{"user_id": 1, "self_description_likes": "horror"}',
        "",
        '{"user_id": 2, "self_description_likes":',   # undecodable
        '{"self_description_likes": "no id"}',        # no user_id
        '{"user_id": 4, "self_description_likes": "   "}',  # whitespace only
        '{"user_id": 5}',                             # no description
        '{"user_id": 0, "self_description_likes": "id zero is still a user"}',
    ])
    out = ContentBasedRecommender(users_path=str(users))._load_user_text()

    assert out == {"1": "horror", "0": "id zero is still a user"}


def test_model_b_missing_metadata_file_is_not_fatal(tmp_path):
    m = ContentBasedRecommender(movies_path=str(tmp_path / "nope.jsonl"),
                                users_path=str(tmp_path / "nope.jsonl"))
    assert m._load_movie_text() == {}
    assert m._load_user_text() == {}


# --------------------------------------------- model A's known-user recommend
# test_model_a_train_recommend_round_trip covers the happy path, but it asks
# for n=5 from a 6-movie catalog, so neither the backfill, the dedupe nor the
# failure fallback ever ran.

def test_model_a_backfills_a_short_als_result_up_to_n(toy_train):
    m = CollaborativeFilteringALS(factors=4, iterations=2)
    m.train(toy_train)
    one = next(iter(m.idx2movie))

    class OneHit:
        def recommend(self, u_idx, items, N, filter_already_liked_items):
            return [one], [1.0]

    m.model = OneHit()
    recs = m.recommend("1", n=4)
    check_list(recs, n=4)
    assert len(recs) == 4, "a short ALS result must be topped up to n"
    assert recs[0] == m.idx2movie[one], "the model's own pick stays first"
    assert set(recs[1:]) <= set(m.popular_movies), "the rest comes from popularity"


def test_model_a_does_not_repeat_movies_when_als_pads_its_output(toy_train):
    """
    Regression: implicit pads its result with index 0 when the catalog holds
    fewer than N items, so mapping ids straight through returned the same
    movie many times -- 20 slots, 6 distinct, on this toy catalog.
    """
    m = CollaborativeFilteringALS(factors=4, iterations=2)
    m.train(toy_train)
    recs = m.recommend("1", n=20)          # n > the 6-movie toy catalog
    check_list(recs, n=20)
    assert len(recs) == len(set(recs))
    # Nothing can be invented beyond the catalog.
    assert set(recs) <= set(m.idx2movie.values())


def test_model_a_falls_back_to_popularity_when_als_raises(toy_train):
    m = CollaborativeFilteringALS(factors=4, iterations=2)
    m.train(toy_train)

    class Boom:
        def recommend(self, *a, **kw):
            raise RuntimeError("ALS exploded")

    m.model = Boom()
    assert m.recommend("1", n=4) == m.popular_movies[:4]
