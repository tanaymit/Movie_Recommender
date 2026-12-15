"""Variant assignment for online experiments (serving/experiments.py, M3 X3)."""
import pytest

from serving.experiments import BASIS_POINTS, Experiment, parse_variants

# Enough users that a 1% deviation from the configured share is far outside
# what the hash could produce by chance. The hash is deterministic, so these
# assertions are reproducible rather than flaky.
POPULATION = [str(i) for i in range(1, 100_001)]


def share_of(experiment, name, users=POPULATION):
    hits = sum(1 for uid in users if experiment.assign(uid) == name)
    return hits / len(users)


# ------------------------------------------------------------ parse_variants

def test_parse_variants_returns_basis_points():
    assert parse_variants("control:20,treatment:80") == (("control", 2000), ("treatment", 8000))


def test_parse_variants_accepts_fractional_percentages_for_a_canary():
    assert parse_variants("canary:0.5,main:99.5") == (("canary", 50), ("main", 9950))


def test_parse_variants_tolerates_whitespace_and_a_trailing_comma():
    assert parse_variants(" a : 50 , b : 50 , ") == (("a", 5000), ("b", 5000))


def test_parse_variants_allows_a_single_arm_at_100_percent():
    assert parse_variants("everyone:100") == (("everyone", BASIS_POINTS),)


@pytest.mark.parametrize("spec, message", [
    ("", "no variants"),
    ("   ", "no variants"),
    ("control", "no share"),
    (":50,b:50", "empty name"),
    ("a:50,a:50", "appears twice"),
    ("a:abc,b:50", "non-numeric"),
    ("a:0,b:100", "must be positive"),
    ("a:-10,b:110", "must be positive"),
    ("a:20,b:70", "add up to 90%"),
    ("a:60,b:60", "add up to 120%"),
])
def test_parse_variants_rejects_a_spec_that_would_silently_misroute(spec, message):
    # Shares that do not sum to 100 would leave part of the traffic in no arm
    # at all, which is worse than refusing to start.
    with pytest.raises(ValueError, match=message):
        parse_variants(spec)


# ------------------------------------------------------------- construction

def test_from_spec_returns_none_when_no_experiment_is_configured():
    assert Experiment.from_spec("", "control:50,treatment:50") is None
    assert Experiment.from_spec("   ", "control:50,treatment:50") is None


def test_from_spec_builds_the_experiment():
    exp = Experiment.from_spec(" e1 ", "control:20,treatment:80", salt="s", scope="COLD")
    assert exp.name == "e1"
    assert exp.variant_names == ("control", "treatment")
    assert exp.salt == "s" and exp.scope == "cold"


def test_an_unknown_scope_is_refused():
    with pytest.raises(ValueError, match="not one of"):
        Experiment.from_spec("e1", "a:100", scope="everyone")


def test_an_experiment_needs_a_name_and_variants():
    with pytest.raises(ValueError, match="needs a name"):
        Experiment(name="", variants=(("a", BASIS_POINTS),))
    with pytest.raises(ValueError, match="no variants"):
        Experiment(name="e1", variants=())


# ---------------------------------------------------------------- assignment

def test_assignment_is_stable_for_the_same_user():
    exp = Experiment.from_spec("e1", "control:50,treatment:50")
    for uid in ("1", "4242", "999999"):
        assert len({exp.assign(uid) for _ in range(50)}) == 1


def test_assignment_survives_rebuilding_the_experiment():
    # No stored state, so a worker restart or a blue/green swap must not move
    # a user between arms mid-experiment.
    first = Experiment.from_spec("e1", "control:50,treatment:50", salt="pepper")
    second = Experiment.from_spec("e1", "control:50,treatment:50", salt="pepper")
    assert [first.assign(u) for u in POPULATION[:2000]] == \
           [second.assign(u) for u in POPULATION[:2000]]


def test_assignment_only_returns_configured_arms():
    exp = Experiment.from_spec("e1", "a:30,b:30,c:40")
    assert {exp.assign(u) for u in POPULATION[:5000]} == {"a", "b", "c"}


@pytest.mark.parametrize("spec, name, expected", [
    ("control:50,treatment:50", "control", 0.50),
    ("control:20,treatment:80", "treatment", 0.80),
    ("canary:5,main:95", "canary", 0.05),
])
def test_assignment_matches_the_configured_share(spec, name, expected):
    exp = Experiment.from_spec("e1", spec)
    assert abs(share_of(exp, name) - expected) < 0.01


def test_two_experiments_split_the_same_users_independently():
    # If the experiment name were left out of the hash, a user in `treatment`
    # for E1 would be in `treatment` for E2 too, and neither result could be
    # read. Independent arms put ~25% of users in both.
    e1 = Experiment.from_spec("e1", "control:50,treatment:50")
    e2 = Experiment.from_spec("e2", "control:50,treatment:50")
    both = sum(1 for u in POPULATION
               if e1.assign(u) == "treatment" and e2.assign(u) == "treatment")
    assert abs(both / len(POPULATION) - 0.25) < 0.01


def test_resalting_reshuffles_the_population():
    plain = Experiment.from_spec("e1", "control:50,treatment:50")
    salted = Experiment.from_spec("e1", "control:50,treatment:50", salt="v2")
    same = sum(1 for u in POPULATION if plain.assign(u) == salted.assign(u))
    assert abs(same / len(POPULATION) - 0.5) < 0.01


# --------------------------------------------------------------------- scope

def test_scope_all_enrolls_known_and_cold_users():
    exp = Experiment.from_spec("e1", "a:100", scope="all")
    assert exp.enrolls(cold=True) and exp.enrolls(cold=False)


def test_scope_cold_leaves_known_users_alone():
    # E1 compares cold-start strategies, so enrolling known users would only
    # add noise and touch graded traffic for nothing.
    exp = Experiment.from_spec("e1", "a:100", scope="cold")
    assert exp.enrolls(cold=True)
    assert not exp.enrolls(cold=False)
