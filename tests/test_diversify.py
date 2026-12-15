"""E3 (M4 fairness R2): the exposure-spreading re-rank and its serving wiring."""
from collections import Counter

from serving.config import ServingConfig
from serving.diversify import DEFAULT_KEEP, diversify, pool_size
from serving.experiments import BEHAVIOUR_VARIANTS, DIVERSIFIED
from serving.model_loader import Recommender

POOL = [f"m{i}" for i in range(60)]


class WideModel:
    """Knows every user and can rank as deep as asked."""
    user2idx = {str(u): u for u in range(500)}
    popular_movies = [f"m{i}" for i in range(30)]

    def __init__(self):
        self.asked = []

    def recommend(self, uid, n=20):
        self.asked.append(n)
        return [f"m{i}" for i in range(n)]


class WideColdModel:
    def __init__(self):
        self.asked = []

    def recommend(self, profile=None, n=20):
        self.asked.append(n)
        return [f"c{i}" for i in range(n)]


# ----------------------------------------------------------------- the function

def test_same_user_always_gets_the_same_list():
    assert diversify(POOL, "123", 20) == diversify(POOL, "123", 20)


def test_different_users_get_different_tails_but_the_same_head():
    a, b = diversify(POOL, "123", 20, keep=6), diversify(POOL, "456", 20, keep=6)
    assert a[:6] == b[:6] == POOL[:6]
    assert a[6:] != b[6:]


def test_keep_equal_to_k_is_a_no_op():
    assert diversify(POOL, "1", 20, keep=20) == POOL[:20]


def test_keep_zero_permutes_everything_but_keeps_the_candidates():
    out = diversify(POOL, "1", 20, keep=0)
    assert out != POOL[:20] and set(out) <= set(POOL) and len(out) == 20


def test_output_is_k_long_and_free_of_duplicates():
    out = diversify(POOL + POOL, "7", 20, keep=5)
    assert len(out) == 20 == len(set(out))


def test_a_short_list_is_returned_whole():
    assert diversify(["a", "b"], "1", 20, keep=6) == ["a", "b"]


def test_degenerate_inputs_do_not_raise():
    assert diversify([], "1", 20) == []
    assert diversify(POOL, "1", 0) == []
    assert diversify(POOL, "1", -5) == []
    assert diversify(None, "1", 20) == []


def test_unusable_keep_falls_back_to_the_model_order():
    """Nothing about diversity is worth a 500; a bad dial returns the ranked list."""
    assert diversify(POOL, "1", 20, keep="six") == POOL[:20]


def test_pool_size_is_bounded_and_never_below_k():
    assert pool_size(20) == 20 * 3
    assert pool_size(20, 1) == 20
    assert pool_size(20, 0) == 20 * 3        # 0 means "unset" -> default
    assert pool_size(20, 10_000) == 20 * 10  # clamped


def test_spreading_actually_reduces_concentration():
    """The point of the change: the same 20 titles stop taking every slot."""
    users = [str(u) for u in range(400)]
    served = Counter()
    spread = Counter()
    for u in users:
        served.update(POOL[:20])
        spread.update(diversify(POOL, u, 20, keep=3))
    top20 = lambda c: sum(v for _, v in c.most_common(20)) / sum(c.values())
    assert top20(served) == 1.0
    assert top20(spread) < 0.60


# ----------------------------------------------------------------- the wiring

def _recommender(**kw):
    return Recommender(WideModel(), "wide", cold_model=WideColdModel(),
                       profiles=None, version="v1", **kw)


def test_known_user_in_the_treatment_arm_gets_a_spread_list_from_a_bigger_pool():
    rec = _recommender(diversify_keep=3)
    control, route_c = rec.recommend_with_route("5", k=20, variant="control")
    treated, route_t = rec.recommend_with_route("5", k=20, variant=DIVERSIFIED)
    assert route_c == route_t == "known"
    assert len(treated) == 20 and treated != control
    assert treated[:3] == control[:3]              # head preserved
    assert 60 in rec.model.asked                   # asked deeper for the treatment
    assert rec.recommend_with_route("5", k=20, variant=DIVERSIFIED)[0] == treated


def test_every_other_arm_is_served_exactly_as_before():
    rec = _recommender(diversify_keep=3)
    base = rec.recommend_with_route("5", k=20, variant=None)[0]
    for variant in (None, "", "control", "holdout"):
        assert rec.recommend_with_route("5", k=20, variant=variant)[0] == base
    assert rec.model.asked == [20] * 5


def test_keep_defaults_when_the_env_var_is_unset():
    assert _recommender().diversify_keep == DEFAULT_KEEP
    assert _recommender(diversify_keep=0).diversify_keep == DEFAULT_KEEP
    assert _recommender(diversify_keep=2).diversify_keep == 2


def test_the_salt_changes_who_sees_what():
    a = _recommender(diversify_keep=3, diversify_salt="one")
    b = _recommender(diversify_keep=3, diversify_salt="two")
    assert a.recommend_with_route("5", 20, DIVERSIFIED)[0] != \
           b.recommend_with_route("5", 20, DIVERSIFIED)[0]


def test_a_model_that_cannot_rank_deep_still_answers():
    class ShallowModel(WideModel):
        def recommend(self, uid, n=20):
            self.asked.append(n)
            return [f"m{i}" for i in range(8)]
    rec = Recommender(ShallowModel(), "shallow", version="v1", diversify_keep=3)
    out, route = rec.recommend_with_route("5", k=20, variant=DIVERSIFIED)
    assert len(out) == 20 and route == "known"     # backfilled, as every path is


def test_the_variant_name_is_registered_as_a_behaviour():
    assert DIVERSIFIED in BEHAVIOUR_VARIANTS


def test_config_reads_the_dials_and_defaults_them_off():
    off = ServingConfig.from_env({})
    assert off.experiment_diversify_keep == 0 and off.experiment_diversify_pool == 0
    on = ServingConfig.from_env({"EXPERIMENT_DIVERSIFY_KEEP": "3",
                                 "EXPERIMENT_DIVERSIFY_POOL": "4"})
    assert on.experiment_diversify_keep == 3 and on.experiment_diversify_pool == 4


# ------------------------------------------- DIVERSIFY=1: the standing setting

def test_standing_setting_spreads_requests_no_experiment_claims():
    on = _recommender(diversify_keep=3, diversify_all=True)
    off = _recommender(diversify_keep=3)
    spread = on.recommend_with_route("5", k=20, variant=None)[0]
    assert spread == off.recommend_with_route("5", k=20, variant=DIVERSIFIED)[0]
    assert spread != off.recommend_with_route("5", k=20, variant=None)[0]
    assert on.info()["diversify"]["enabled"] is True
    assert off.info()["diversify"] == {"enabled": False}


def test_standing_setting_leaves_a_running_experiments_arms_alone():
    on = _recommender(diversify_keep=3, diversify_all=True)
    off = _recommender(diversify_keep=3)
    assert on.recommend_with_route("5", 20, "control")[0] == \
        off.recommend_with_route("5", 20, "control")[0]


def test_config_reads_the_standing_setting_and_defaults_it_off():
    off = ServingConfig.from_env({})
    assert off.diversify is False and off.diversify_keep == 0 and off.diversify_salt == ""
    on = ServingConfig.from_env({"DIVERSIFY": "1", "DIVERSIFY_KEEP": "3", "DIVERSIFY_SALT": "s"})
    assert on.diversify is True and on.diversify_keep == 3 and on.diversify_salt == "s"
