"""M4 safety: no R movie for users under 17, no NC-17 for users under 18 (serving/safety.py)."""

import json
import sqlite3

from pipeline.profiles_db import build_profiles_db
from pipeline import safety_list
from serving.config import ServingConfig
from serving.model_loader import Recommender
from serving.safety import SafetyFilter, load_safety, us_certification
from serving.user_profiles import ProfileDB

RESTRICTED = {"pulp+fiction+1994": "R", "showgirls+1995": "NC-17", "heat+1995": "R"}
AGES = {"1": 12, "2": 17, "3": 18, "4": 45}


def movie(mid, *certs, country="US"):
    return {"id": mid, "release_dates": {"results": [
        {"iso_3166_1": country, "release_dates": [{"certification": c} for c in certs]}]}}


class Model:
    """Known users get R-heavy lists; popular_movies is the refill source."""
    user2idx = {"1": 0, "2": 1, "3": 2, "4": 3}
    popular_movies = ["heat+1995", "toy+story+1995", "up+2009", "shrek+2001", "cars+2006"]

    def __init__(self):
        self.asked = []

    def has_user(self, uid):
        return uid in self.user2idx

    def recommend(self, uid, n=20):
        self.asked.append(n)
        return (["pulp+fiction+1994", "toy+story+1995", "showgirls+1995", "heat+1995", "up+2009",
                 "shrek+2001", "cars+2006", "coco+2017", "brave+2012"])[:n]


def recommender(ages=AGES, restricted=RESTRICTED):
    model = Model()
    safety = SafetyFilter(restricted, lambda uid: ages.get(uid))
    return Recommender(model, "Model B", version="v1", safety=safety), model


# ------------------------------------------------------------------ the rule

def test_most_restrictive_us_certification_counts():
    assert us_certification(movie("a", "PG-13", "R")) == "R"          # theatrical R beats a PG-13 cut
    assert us_certification(movie("a", "NR", "")) is None               # unrated is not a limit
    assert us_certification(movie("a", "R", country="DE")) is None      # only US certifications
    assert us_certification({"id": "a"}) is None


def test_blocked_sets_follow_the_age_brackets():
    f = SafetyFilter(RESTRICTED, lambda uid: AGES.get(uid))
    assert f.blocked_for("1") == {"pulp+fiction+1994", "showgirls+1995", "heat+1995"}   # 12
    assert f.blocked_for("2") == {"showgirls+1995"}                                     # 17: R ok
    assert f.blocked_for("3") is None and f.blocked_for("4") is None                     # adults
    assert f.blocked_for("999") is None                                                  # unknown age


def test_filter_keeps_order_and_refills_from_the_allowed_popular_list():
    f = SafetyFilter(RESTRICTED, lambda uid: None)
    out = f.filter(["pulp+fiction+1994", "up+2009", "heat+1995"], frozenset(RESTRICTED), 3,
                   fill=["heat+1995", "up+2009", "toy+story+1995", "cars+2006"])
    assert out == ["up+2009", "toy+story+1995", "cars+2006"]


# ------------------------------------------------------------- in the service

def test_a_child_gets_no_restricted_movie_and_a_full_list():
    rec, model = recommender()
    recs, route = rec.recommend_with_route("1", k=5)
    assert route == "known" and len(recs) == 5
    assert not set(recs) & set(RESTRICTED)
    assert model.asked == [15]                      # over-fetched 3 x k for the filter


def test_a_17_year_old_may_get_r_but_not_nc17():
    recs, _ = recommender()[0].recommend_with_route("2", k=5)
    assert "pulp+fiction+1994" in recs and "showgirls+1995" not in recs


def test_adults_and_unknown_ages_are_served_exactly_as_before():
    rec, model = recommender()
    plain = Recommender(Model(), "Model B", version="v1")
    for uid in ("3", "4", "999"):
        assert rec.recommend_with_route(uid, k=5) == plain.recommend_with_route(uid, k=5)
    assert model.asked == [5, 5, 5]                 # never over-fetched for them


def test_a_failing_age_lookup_serves_unfiltered_instead_of_erroring():
    def broken(uid):
        raise RuntimeError("db gone")
    rec = Recommender(Model(), "Model B", version="v1", safety=SafetyFilter(RESTRICTED, broken))
    recs, route = rec.recommend_with_route("1", k=3)
    assert route == "known" and len(recs) == 3


def test_filter_off_by_default_and_a_broken_list_makes_health_degraded(tmp_path):
    assert load_safety(False, str(tmp_path / "x.json"), lambda u: None) == (None, None)
    safety, error = load_safety(True, str(tmp_path / "missing.json"), lambda u: None)
    assert safety is None and "unusable" in error
    info = Recommender(Model(), "Model B", version="v1", safety_error=error).info()
    assert info["status"] == "degraded" and info["safety"]["enabled"] is False
    good = tmp_path / "r.json"
    good.write_text(json.dumps({"movies": RESTRICTED}))
    safety, error = load_safety(True, str(good), lambda u: None)
    assert error is None and safety.info()["restricted_movies"] == 3


def test_config_reads_the_flag_and_defaults_the_list_next_to_the_profile_db():
    c = ServingConfig.from_env({"SAFETY_FILTER": "1", "COLD_START_PROFILES_DB": "/profiles/profiles.sqlite"})
    assert c.safety_filter and c.safety_restricted_movies == "/profiles/restricted_movies.json"
    assert ServingConfig.from_env({}).safety_filter is False


# ------------------------------------------------------------------ data side

def test_profile_db_stores_ages_and_old_files_without_the_column_still_work(tmp_path):
    users = tmp_path / "users.jsonl"
    users.write_text("".join(json.dumps(u) + "\n" for u in (
        {"user_id": 1, "age": 12, "self_description_likes": "cartoons"},
        {"user_id": 2, "age": "old"}, {"user_id": 3, "age": 40})))
    db = tmp_path / "profiles.sqlite"
    build_profiles_db(str(users), str(db))
    pdb = ProfileDB(str(db))
    assert (pdb.age("1"), pdb.age("2"), pdb.age("3"), pdb.age("9")) == (12, None, 40, None)
    assert pdb.get("1")["self_description_likes"] == "cartoons"   # old reader unaffected

    old = tmp_path / "old.sqlite"
    conn = sqlite3.connect(old)
    conn.execute("CREATE TABLE profiles (user_id TEXT PRIMARY KEY, likes TEXT, dislikes TEXT)")
    conn.execute("INSERT INTO profiles VALUES ('1', 'x', '')")
    conn.commit()
    conn.close()
    old_db = ProfileDB(str(old))
    assert old_db.age("1") is None and old_db.get("1")["self_description_likes"] == "x"


def test_safety_list_writes_restricted_movies_only(tmp_path):
    movies = tmp_path / "movies.jsonl"
    movies.write_text("\n".join(json.dumps(m) for m in (
        movie("pulp+fiction+1994", "R"), movie("toy+story+1995", "G"),
        movie("showgirls+1995", "NC-17"), movie("odd+2000", "NR"))) + "\nnot json\n")
    out = tmp_path / "profiles" / "restricted_movies.json"
    restricted, counts = safety_list.build(str(movies))
    safety_list.write(restricted, counts, str(out))
    data = json.loads(out.read_text())
    assert data["movies"] == {"pulp+fiction+1994": "R", "showgirls+1995": "NC-17"}
    assert counts["G"] == 1 and counts["none"] == 1 and counts["bad_lines"] == 1


def test_metric_counts_restricted_movies_the_top_k_would_have_shown(monkeypatch):
    """The over-fetched list always has k allowed movies; the count must use the top k."""
    calls = []
    monkeypatch.setattr("serving.safety.metrics.record_safety",
                        lambda outcome, removed=0: calls.append((outcome, removed)))
    f = SafetyFilter(RESTRICTED, lambda uid: None)
    f.filter(["pulp+fiction+1994", "up+2009", "heat+1995", "cars+2006", "coco+2017"],
             frozenset(RESTRICTED), 2)
    f.filter(["up+2009", "cars+2006", "heat+1995"], frozenset(RESTRICTED), 2)
    assert calls == [("filtered", 1), ("clean", 0)]


def test_safety_audit_counts_too_young_lists_per_group(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
    import safety_audit as sa
    log = tmp_path / "log"
    log.mkdir()
    rows = [{"ts": "2026-12-02T10:00:00+00:00", "user_id": "1", "route": "known",
             "recs": ["pulp+fiction+1994", "toy+story+1995"]},
            {"ts": "2026-12-02T10:00:00+00:00", "user_id": "2", "route": "known",
             "recs": ["pulp+fiction+1994", "toy+story+1995"]},
            {"ts": "2026-12-02T13:00:00+00:00", "user_id": "1", "route": "known",
             "recs": ["toy+story+1995", "up+2009"]}]
    (log / "requests-20261202-x-1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    users = tmp_path / "users.jsonl"
    users.write_text('{"user_id": 1, "age": 12}\n{"user_id": 2, "age": 17}\n')
    movies = tmp_path / "movies.jsonl"
    movies.write_text(json.dumps(movie("pulp+fiction+1994", "R")) + "\n" + json.dumps(movie("toy+story+1995", "G")) + "\n")
    out = tmp_path / "a.json"
    sa.main(["--request-log", str(log), "--users", str(users), "--movies", str(movies),
             "--deploy", "2026-12-02T12:00:00Z", "--hours", "2", "--out-json", str(out),
             "--out-svg", str(tmp_path / "a.svg")])
    r = json.loads(out.read_text())["windows_result"]
    assert r["before"]["under17"]["lists_with_any"] == 1.0 and r["before"]["under17"]["restricted_share"] == 0.5
    assert r["before"]["age17"]["lists_with_any"] == 0.0          # R is allowed at 17
    assert r["after"]["under17"]["lists_with_any"] == 0.0 and r["after"]["under17"]["full_lists"] == 0.0


def test_safety_filter_composes_with_the_e3_diversified_arm():
    """A child in E3's diversified arm: spread list, still no restricted movie, still full."""
    from serving.experiments import DIVERSIFIED

    class Big(Model):
        def recommend(self, uid, n=20):
            self.asked.append(n)
            base = ["pulp+fiction+1994", "showgirls+1995", "heat+1995"]
            return (base + [f"kids{i}+2000" for i in range(200)])[:n]

    model = Big()
    rec = Recommender(model, "Model B", version="v1", diversify_keep=3, diversify_salt="s",
                      safety=SafetyFilter(RESTRICTED, lambda uid: AGES.get(uid)))
    recs, route = rec.recommend_with_route("1", k=20, variant=DIVERSIFIED)
    assert len(recs) == 20 and not set(recs) & set(RESTRICTED) and route == "known"
    assert model.asked == [180]                      # 3 x k for safety, then the E3 pool on top
    adult, _ = rec.recommend_with_route("4", k=20, variant=DIVERSIFIED)
    assert adult[:3] == ["pulp+fiction+1994", "showgirls+1995", "heat+1995"]   # adults unaffected
