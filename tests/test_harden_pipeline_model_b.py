"""Red-team R05 regressions for Model B popularity (models/model_b/content_based.py)."""

from collections import Counter

from models.model_b.content_based import ContentBasedRecommender


def test_repeated_ratings_by_one_user_count_once(data_dir, toy_train):
    """300 re-ratings from one account used to make an obscure movie #1 for everyone."""
    poisoned = {"ratings": toy_train["ratings"] + [("666", "shrek+2001", 10.0)] * 300,
                "watches": toy_train["watches"]}
    m = ContentBasedRecommender()
    m.train(poisoned)
    counts = m.popularity_counts(poisoned["ratings"], poisoned["watches"])
    assert counts["shrek+2001"] == 2          # users 2 and 666, not 301
    assert m.popular_movies[0] == "toy+story+1995"
    assert m.popular_movies.index("shrek+2001") > m.popular_movies.index("alien+1979")
    assert m.recommend("no-history-user", n=1) == ["toy+story+1995"]


def test_clean_data_popularity_matches_row_counts(toy_train):
    """No duplicate rows -> exactly the old per-row counts (behaviour preserved)."""
    rows = Counter(m for k in ("ratings", "watches") for _, m, _ in toy_train[k])
    assert ContentBasedRecommender.popularity_counts(
        toy_train["ratings"], toy_train["watches"]) == rows


def test_ids_missing_from_the_catalog_are_not_served(data_dir, toy_train):
    junk = [(str(9000 + i), "totally+fake+movie", 10.0) for i in range(50)]
    m = ContentBasedRecommender()
    m.train({"ratings": toy_train["ratings"] + junk, "watches": toy_train["watches"]})
    assert "totally+fake+movie" not in m.movie_ids
    assert "totally+fake+movie" not in m.popular_movies
    assert "totally+fake+movie" not in m.recommend("1") + m.recommend("unknown")


def test_without_a_catalog_interaction_ids_are_still_used(tmp_path, toy_train):
    """No movies.jsonl (tests, --allow-missing-metadata): old fallback kept."""
    import pytest
    m = ContentBasedRecommender(movies_path=str(tmp_path / "none.jsonl"),
                                users_path=str(tmp_path / "none.jsonl"))
    with pytest.warns(RuntimeWarning):
        m.train(toy_train)
    assert "toy+story+1995" in m.movie_ids
