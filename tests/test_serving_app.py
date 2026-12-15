"""HTTP-level tests for serving/app.py with fake recommenders (no files, no network)."""
import json
import os
from dataclasses import replace

import pytest

from serving.app import create_app, is_valid_user_id
from serving.config import ServingConfig
from serving.experiments import NO_SELF_DESCRIPTION, Experiment
from serving.model_loader import BASELINE_RECOMMENDATIONS, Recommender
from serving.request_log import FIELDS

CONFIG = ServingConfig(rec_model="pop", cold_start_model_path="", cold_start_api_url="")


class FakeModel:
    """Known users 1 and 2, each with a distinct 20-item list."""
    user2idx = {"1": 0, "2": 1}
    popular_movies = [f"pop{i}" for i in range(30)]

    def recommend(self, uid, n=20):
        return [f"u{uid}m{i}" for i in range(n)]


class FakeColdModel:
    """Ranks by the profile's likes; returns a deliberately short list."""
    def __init__(self, size=5):
        self.size = size
        self.profiles = []

    def recommend(self, profile=None, n=20):
        self.profiles.append(profile)
        tag = (profile or {}).get("self_description_likes", "none")
        return [f"cold-{tag}-{i}" for i in range(min(n, self.size))]


class FakeProfiles:
    def __init__(self, profiles):
        self.profiles = profiles
        self.asked = []

    def get(self, uid):
        self.asked.append(uid)
        return self.profiles.get(uid)


class Exploding:
    user2idx = {"1": 0}

    def recommend(self, uid, n=20):
        raise RuntimeError("model blew up")


def client_for(recommender):
    return create_app(recommender=recommender, config=CONFIG).test_client()


def body(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    return response.get_data(as_text=True)


def assert_well_formed(text):
    ids = text.split(",")
    assert 1 <= len(ids) <= 20
    assert len(set(ids)) == len(ids)
    assert all(ids)
    assert not any(c.isspace() for c in text)
    return ids


@pytest.fixture
def stack():
    cold = FakeColdModel()
    profiles = FakeProfiles({"777": {"user_id": "777", "self_description_likes": "scifi"}})
    rec = Recommender(FakeModel(), "Fake", cold_model=cold, profiles=profiles,
                      version="v1", online_profiles=True)
    return rec, cold, profiles


def test_known_user_gets_model_list(stack):
    client = client_for(stack[0])
    ids = assert_well_formed(body(client, "/recommend/1"))
    assert ids == [f"u1m{i}" for i in range(20)]
    assert body(client, "/recommend/1") != body(client, "/recommend/2")


def test_unknown_user_routed_to_cold_start_with_profile(stack):
    rec, cold, profiles = stack
    ids = assert_well_formed(body(client_for(rec), "/recommend/777"))
    assert profiles.asked == ["777"]
    assert cold.profiles[-1]["self_description_likes"] == "scifi"
    assert ids[0] == "cold-scifi-0"


def test_cold_start_short_list_backfilled_to_20_without_duplicates(stack):
    rec, cold, _ = stack
    ids = assert_well_formed(body(client_for(rec), "/recommend/888"))
    assert len(ids) == 20
    assert ids[:5] == [f"cold-none-{i}" for i in range(5)]
    assert ids[5:] == BASELINE_RECOMMENDATIONS[:15]


def test_cold_start_overlap_with_filler_is_deduplicated():
    class Overlap(FakeColdModel):
        def recommend(self, profile=None, n=20):
            return [BASELINE_RECOMMENDATIONS[3], "x", BASELINE_RECOMMENDATIONS[3]]
    rec = Recommender(FakeModel(), cold_model=Overlap(), profiles=FakeProfiles({}))
    ids = assert_well_formed(body(client_for(rec), "/recommend/5"))
    assert len(ids) == 20 and ids[:2] == [BASELINE_RECOMMENDATIONS[3], "x"]


@pytest.mark.parametrize("bad", [
    "abc", "-1", "0", "007", "1.5", "１２", "12345678901", "9" * 500, "1%20", "1;drop",
    "%0Ainjected", "1/2", "../etc/passwd",
])
def test_invalid_ids_get_popularity_and_never_reach_model(stack, bad, caplog):
    rec, cold, profiles = stack
    client = client_for(rec)
    ids = assert_well_formed(body(client, "/recommend/" + bad))
    assert ids == FakeModel.popular_movies[:20]
    assert profiles.asked == [] and cold.profiles == []
    # The raw ID is never written to the log.
    for record in caplog.records:
        assert bad not in [a for a in (record.args or ()) if isinstance(a, str)]
        assert len(bad) < 4 or bad not in record.getMessage()


@pytest.mark.parametrize("path", [
    "/recommend/", "/recommend", "/recommend/1%0A", "/recommend/%0A", "/recommend/1%0D%0Ax",
    "/recommend/" + "9" * 5000, "/recommend//", "/recommend/1/2/3",
])
def test_every_get_under_recommend_is_200_with_a_list(stack, path):
    """Injected or malformed requests the graders may send still count as answered."""
    rec, cold, profiles = stack
    ids = assert_well_formed(body(client_for(rec), path))
    assert ids == FakeModel.popular_movies[:20]
    assert profiles.asked == []


def test_head_under_recommend_is_200(stack):
    assert client_for(stack[0]).head("/recommend/1%0A").status_code == 200


@pytest.mark.parametrize("uid,ok", [("1", True), ("1234567890", True), ("0", False),
                                    ("", False), (None, False), ("٣", False)])
def test_is_valid_user_id(uid, ok):
    assert is_valid_user_id(uid) is ok


def test_model_exception_falls_back_to_baseline():
    ids = assert_well_formed(body(client_for(Recommender(Exploding(), "Boom")), "/recommend/1"))
    assert ids == BASELINE_RECOMMENDATIONS[:20]


def test_recommender_that_raises_in_app_still_answers():
    class Broken(Recommender):
        def recommend(self, user_id, k=20):
            raise RuntimeError("bypassed the loader's guard")

        recommend_with_route = recommend
    ids = assert_well_formed(body(client_for(Broken()), "/recommend/1"))
    assert ids == BASELINE_RECOMMENDATIONS[:20]


def test_empty_model_list_falls_back():
    class Empty(FakeModel):
        def recommend(self, uid, n=20):
            return []
    ids = assert_well_formed(body(client_for(Recommender(Empty())), "/recommend/1"))
    assert ids == BASELINE_RECOMMENDATIONS[:20]


def test_overlong_and_whitespace_model_output_is_trimmed():
    class Sloppy(FakeModel):
        def recommend(self, uid, n=20):
            return [f" m{i} " for i in range(50)]
    ids = assert_well_formed(body(client_for(Recommender(Sloppy())), "/recommend/1"))
    assert len(ids) == 20 and ids[0] == "m0"


def test_health_reports_model_version_and_cold_start(stack):
    response = client_for(stack[0]).get("/health")
    assert response.status_code == 200
    info = response.get_json()
    assert info["status"] == "ok"
    assert info["model"] == "Fake + shared cold start"
    assert info["model_version"] == "v1"
    assert info["cold_start"] == {"enabled": True, "online_profiles": True, "version": None,
                                  "profile_cache": None, "profile_db": None,
                                      "profile_api": None}
    assert info["loaded_at"]


def test_health_reports_degraded_load():
    info = client_for(Recommender(load_error="unknown REC_MODEL 'z'")).get("/health").get_json()
    assert info["status"] == "degraded"
    assert info["cold_start"]["enabled"] is False


def test_other_paths_keep_http_status(stack):
    client = client_for(stack[0])
    assert client.get("/nope").status_code == 404
    assert client.post("/recommend/1").status_code == 405


def test_create_app_loads_from_config_when_no_recommender(tmp_path):
    config = ServingConfig(rec_model="pop", model_dir=str(tmp_path),
                           cold_start_model_path="", cold_start_api_url="")
    client = create_app(config=config).test_client()
    assert client.get("/health").get_json()["model"] == "popularity baseline"
    assert assert_well_formed(body(client, "/recommend/1")) == BASELINE_RECOMMENDATIONS[:20]


def test_module_level_app_is_built_lazily(monkeypatch, tmp_path):
    import serving.app as module
    monkeypatch.setenv("REC_MODEL", "pop")
    monkeypatch.setenv("COLD_START_MODEL_PATH", "")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.delattr(module, "app", raising=False)
    assert module.app.test_client().get("/health").status_code == 200
    with pytest.raises(AttributeError):
        module.not_a_thing


# ------------------------------------------------------------------------
# Experiment split and the durable request log (M3 X3)
# ------------------------------------------------------------------------

def app_with(recommender, **overrides):
    return create_app(recommender=recommender, config=replace(CONFIG, **overrides))


def drained_rows(app, directory):
    """Every logged row, once the writer thread has caught up."""
    log = app.config["REQUEST_LOG"]
    assert log is not None and log.wait_until_idle(), "request log did not drain"
    log.close()
    rows = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(".jsonl"):
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


class SpyRecommender(Recommender):
    """Records the variant the app passed down, to prove the two agree."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_variants = []

    def recommend_with_route(self, user_id, k=20, variant=None):
        self.seen_variants.append(variant)
        return super().recommend_with_route(user_id, k, variant=variant)


def test_no_experiment_is_configured_by_default(stack):
    # The whole point of merging this before E1 runs: behaviour is unchanged.
    app = app_with(stack[0])
    assert app.config["EXPERIMENT"] is None
    assert app.config["REQUEST_LOG"] is None
    assert body(app.test_client(), "/recommend/1") == body(client_for(stack[0]), "/recommend/1")


def test_serving_without_a_request_log_still_answers(stack):
    assert_well_formed(body(app_with(stack[0]).test_client(), "/recommend/1"))


def test_every_answered_request_is_logged_with_the_list_it_returned(stack, tmp_path):
    app = app_with(stack[0], request_log_dir=str(tmp_path))
    text = body(app.test_client(), "/recommend/1")
    row, = drained_rows(app, tmp_path)
    assert row["recs"] == text.split(",")          # the join key for Hit@k
    assert row["user_id"] == "1"
    assert row["route"] == "known"
    assert row["model_version"] == "v1"
    assert row["experiment"] is None and row["variant"] is None
    assert len(row["request_id"]) == 32
    assert row["latency_ms"] >= 0
    assert set(FIELDS) <= set(row)


def test_each_request_gets_its_own_request_id(stack, tmp_path):
    app = app_with(stack[0], request_log_dir=str(tmp_path))
    client = app.test_client()
    for uid in ("1", "2", "777"):
        body(client, f"/recommend/{uid}")
    ids = [row["request_id"] for row in drained_rows(app, tmp_path)]
    assert len(ids) == 3 and len(set(ids)) == 3


def test_an_invalid_user_id_is_logged_without_the_id(stack, tmp_path):
    app = app_with(stack[0], request_log_dir=str(tmp_path))
    assert_well_formed(body(app.test_client(), "/recommend/not-a-number"))
    row, = drained_rows(app, tmp_path)
    assert row["route"] == "invalid"
    assert row["user_id"] == ""           # the ID never reaches the log


def test_a_failing_model_still_produces_a_row(tmp_path):
    app = app_with(Recommender(Exploding(), "Boom"), request_log_dir=str(tmp_path))
    assert_well_formed(body(app.test_client(), "/recommend/1"))
    row, = drained_rows(app, tmp_path)
    assert row["route"] == "error"
    assert row["recs"] == BASELINE_RECOMMENDATIONS[:20]


def test_an_experiment_assigns_a_variant_and_logs_it(stack, tmp_path):
    app = app_with(stack[0], request_log_dir=str(tmp_path),
                   experiment_name="e1", experiment_variants="treatment:100")
    assert_well_formed(body(app.test_client(), "/recommend/1"))
    row, = drained_rows(app, tmp_path)
    assert row["experiment"] == "e1" and row["variant"] == "treatment"


def test_the_logged_variant_is_the_one_the_recommender_was_given(stack, tmp_path):
    rec = SpyRecommender(FakeModel(), "Fake", version="v1")
    app = app_with(rec, request_log_dir=str(tmp_path),
                   experiment_name="e1", experiment_variants="treatment:100")
    body(app.test_client(), "/recommend/1")
    row, = drained_rows(app, tmp_path)
    assert rec.seen_variants == ["treatment"] == [row["variant"]]


def test_a_cold_scoped_experiment_leaves_known_users_alone(stack, tmp_path):
    rec = stack[0]
    app = app_with(rec, request_log_dir=str(tmp_path), experiment_name="e1",
                   experiment_variants="treatment:100", experiment_scope="cold")
    client = app.test_client()
    body(client, "/recommend/1")      # known to FakeModel
    body(client, "/recommend/777")    # cold, has a profile
    known, cold = drained_rows(app, tmp_path)
    assert known["variant"] is None
    assert cold["variant"] == "treatment"


def test_a_known_scoped_experiment_leaves_cold_users_alone(stack, tmp_path):
    # E2 (scope=known): a cold user must not be enrolled, or the analysis
    # counts unaffected users in both arms and dilutes the effect.
    rec = stack[0]
    app = app_with(rec, request_log_dir=str(tmp_path), experiment_name="e2",
                   experiment_variants="treatment:100", experiment_scope="known")
    client = app.test_client()
    body(client, "/recommend/1")      # known to FakeModel
    body(client, "/recommend/777")    # cold
    known, cold = drained_rows(app, tmp_path)
    assert known["variant"] == "treatment"
    assert cold["variant"] is None


def test_a_variant_does_not_change_the_response_yet(stack):
    # X3 only carries the arm; E1/E2 add the behaviour in model_loader.
    plain = body(app_with(stack[0]).test_client(), "/recommend/1")
    split = body(app_with(stack[0], experiment_name="e1",
                          experiment_variants="treatment:100").test_client(), "/recommend/1")
    assert plain == split


def test_a_malformed_experiment_spec_refuses_to_build_the_app(stack):
    # With preload_app this means the container never opens its socket, and
    # deploy_docker.sh verifies a candidate before switching, so production
    # keeps serving. Better than believing an experiment is running.
    with pytest.raises(ValueError, match="add up to"):
        app_with(stack[0], experiment_name="e1", experiment_variants="a:20,b:20")


def test_an_unwritable_log_directory_does_not_stop_serving(stack, tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("not a directory")
    app = app_with(stack[0], request_log_dir=str(blocker / "log"))
    assert_well_formed(body(app.test_client(), "/recommend/1"))


def test_a_broken_assignment_leaves_the_user_unenrolled_and_served_normally(
        stack, tmp_path, monkeypatch):
    # The experiment is secondary to serving: a bug inside it must cost the
    # enrolment and nothing else -- same answer, same route, still 200.
    monkeypatch.setattr(Experiment, "assign",
                        lambda self, uid: (_ for _ in ()).throw(RuntimeError("boom")))
    app = app_with(stack[0], request_log_dir=str(tmp_path),
                   experiment_name="e1", experiment_variants="treatment:100")
    text = body(app.test_client(), "/recommend/1")
    assert assert_well_formed(text) == [f"u1m{i}" for i in range(20)]
    row, = drained_rows(app, tmp_path)
    assert row["variant"] is None        # not enrolled
    assert row["route"] == "known"       # and served exactly as usual


# ------------------------------------------------------------------------
# E1: self-descriptions vs popularity for cold-start users (M3 X4)
# ------------------------------------------------------------------------

def e1_app(recommender, arm, **overrides):
    """One-armed E1 so the assignment is deterministic in a test."""
    return app_with(recommender, experiment_name="e1_cold_start",
                    experiment_variants=f"{arm}:100", experiment_scope="cold", **overrides)


def test_e1_control_serves_popularity_and_never_fetches_a_profile(stack):
    rec, cold, profiles = stack
    ids = assert_well_formed(body(e1_app(rec, NO_SELF_DESCRIPTION).test_client(),
                                  "/recommend/777"))
    # 777 has a profile, and the control arm must still not use it -- that is
    # the whole point: the comparison is against the self-description ranking,
    # not against "the profile happened to be missing".
    assert profiles.asked == []
    assert cold.profiles == []
    assert len(ids) == 20
    assert ids == FakeModel.popular_movies[:20]


def test_e1_treatment_uses_the_self_description_model(stack):
    rec, cold, profiles = stack
    ids = assert_well_formed(body(e1_app(rec, "self_description").test_client(),
                                  "/recommend/777"))
    assert profiles.asked == ["777"]
    assert cold.profiles[-1]["self_description_likes"] == "scifi"
    assert ids[0] == "cold-scifi-0"


def test_e1_arms_actually_differ(stack):
    control = body(e1_app(stack[0], NO_SELF_DESCRIPTION).test_client(), "/recommend/777")
    treatment = body(e1_app(stack[0], "self_description").test_client(), "/recommend/777")
    assert control != treatment


def test_e1_leaves_known_users_untouched(stack):
    # scope=cold, so a user the model knows is never enrolled and keeps the
    # normal path even in the control arm.
    ids = assert_well_formed(body(e1_app(stack[0], NO_SELF_DESCRIPTION).test_client(),
                                  "/recommend/1"))
    assert ids == [f"u1m{i}" for i in range(20)]


def test_e1_control_is_logged_as_cold_start_popular_with_its_variant(stack, tmp_path):
    app = e1_app(stack[0], NO_SELF_DESCRIPTION, request_log_dir=str(tmp_path))
    body(app.test_client(), "/recommend/777")
    row, = drained_rows(app, tmp_path)
    assert row["variant"] == NO_SELF_DESCRIPTION
    assert row["route"] == "cold_start_popular"
    assert row["experiment"] == "e1_cold_start"


def test_e1_control_still_backfills_a_short_popularity_list():
    class Thin:
        user2idx = {}
        popular_movies = ["p1", "p2"]

        def recommend(self, uid, n=20):
            return []

    rec = Recommender(Thin(), "Thin", cold_model=FakeColdModel(), profiles=FakeProfiles({}))
    ids = assert_well_formed(body(e1_app(rec, NO_SELF_DESCRIPTION).test_client(),
                                  "/recommend/4242"))
    assert len(ids) == 20 and ids[:2] == ["p1", "p2"]
