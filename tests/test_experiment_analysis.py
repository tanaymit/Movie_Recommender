"""Per-variant analysis and its statistics (pipeline/experiment.py, M3 X3/X4)."""
import json
import math

import pytest
from scipy.stats import chi2_contingency, norm

from pipeline.experiment import (_normal_two_sided, analyse, bootstrap_mean_difference,
                                 describe, enrolment, format_report, mann_whitney,
                                 request_log_paths, two_proportion_test)


# --------------------------------------------------------------- fixtures

def rec(t, uid, movies, status=200):
    joined = "+".join(movies) if isinstance(movies, str) else ",".join(movies)
    return (f"2026-10-24T{t},{uid},recommendation request vm:8082, "
            f"status {status}, result: {joined}, 5ms")


def watch(t, uid, movie, minute=1):
    return f"2026-10-24T{t},{uid},GET /data/m/{movie}/{minute}.mpg"


def rate(t, uid, movie, rating):
    return f"2026-10-24T{t},{uid},GET /rate/{movie}={rating}"


def snapshot(tmp_path, lines, name="events.log"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return [str(path)]


def log_rows(tmp_path, rows, name="requests-20261024-host-1.jsonl"):
    directory = tmp_path / "request-log"
    directory.mkdir(exist_ok=True)
    (directory / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return directory


def row(uid, variant, experiment="e1", ts="2026-10-24T10:00:00.000+00:00", **extra):
    base = {"request_id": f"id{uid}", "ts": ts, "user_id": str(uid), "route": "cold_start",
            "experiment": experiment, "variant": variant, "model_version": "v1",
            "cold_start_version": None, "recs": ["a"], "latency_ms": 4.0}
    base.update(extra)
    return base


# ------------------------------------------------------------ path globbing

def test_a_directory_is_globbed_for_jsonl_files(tmp_path):
    directory = log_rows(tmp_path, [row(1, "control")])
    (directory / "requests-20261024-host-2.jsonl").write_text("")
    (directory / "notes.txt").write_text("ignore me")
    found = request_log_paths(str(directory))
    assert [p.rsplit("/", 1)[-1] for p in found] == [
        "requests-20261024-host-1.jsonl", "requests-20261024-host-2.jsonl"]


def test_explicit_files_are_used_as_given(tmp_path):
    directory = log_rows(tmp_path, [row(1, "control")])
    one = str(directory / "requests-20261024-host-1.jsonl")
    assert request_log_paths([one]) == [one]


def test_an_empty_directory_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no request-log files"):
        enrolment(str(tmp_path / "empty"))


# ------------------------------------------------------------- enrolment

def test_enrolment_reads_the_arms_from_the_log(tmp_path):
    directory = log_rows(tmp_path, [row(1, "control"), row(2, "treatment"), row(3, "control")])
    name, assignment, stats = enrolment(str(directory))
    assert name == "e1"
    assert assignment == {"1": "control", "2": "treatment", "3": "control"}
    assert stats["counts"]["enrolled_users"] == 3


def test_rows_without_an_arm_are_not_enrolled(tmp_path):
    # Request-log rows exist for every answered request, enrolled or not.
    directory = log_rows(tmp_path, [
        row(1, "control"),
        row(2, None, experiment=None),
        row(3, None),
    ])
    _, assignment, stats = enrolment(str(directory))
    assert assignment == {"1": "control"}
    assert stats["counts"]["rows_not_enrolled"] == 2


def test_a_user_seen_in_two_arms_is_dropped(tmp_path):
    # Means the salt or the shares changed mid-run; keeping them would bias
    # whichever arm they happened to land in last.
    directory = log_rows(tmp_path, [row(1, "control"), row(1, "treatment"), row(2, "treatment")])
    _, assignment, stats = enrolment(str(directory))
    assert assignment == {"2": "treatment"}
    assert stats["counts"]["users_in_several_arms_dropped"] == 1


def test_unparsable_and_user_less_rows_are_counted_not_fatal(tmp_path):
    directory = log_rows(tmp_path, [row(1, "control")])
    path = directory / "requests-20261024-host-1.jsonl"
    with open(path, "a") as handle:
        handle.write("{not json\n")
        handle.write(json.dumps(row("", "control")) + "\n")
        handle.write("\n")
    _, assignment, stats = enrolment(str(directory))
    assert assignment == {"1": "control"}
    assert stats["counts"]["unparsable_rows"] == 1
    assert stats["counts"]["rows_without_a_user"] == 1


def test_several_experiments_need_an_explicit_choice(tmp_path):
    directory = log_rows(tmp_path, [row(1, "control"), row(2, "t", experiment="e2")])
    with pytest.raises(ValueError, match="several experiments"):
        enrolment(str(directory))
    _, assignment, _ = enrolment(str(directory), experiment="e2")
    assert assignment == {"2": "t"}


def test_a_log_with_no_enrolled_rows_is_an_error(tmp_path):
    directory = log_rows(tmp_path, [row(1, None, experiment=None)])
    with pytest.raises(ValueError, match="no enrolled rows"):
        enrolment(str(directory))


def test_enrolment_reports_the_observed_time_range(tmp_path):
    directory = log_rows(tmp_path, [
        row(1, "control", ts="2026-10-24T10:00:00.000+00:00"),
        row(2, "control", ts="2026-10-24T18:30:00.000+00:00"),
    ])
    _, _, stats = enrolment(str(directory))
    assert stats["first_row"].startswith("2026-10-24T10:00")
    assert stats["last_row"].startswith("2026-10-24T18:30")


# ----------------------------------------------------------------- statistics

@pytest.mark.parametrize("z", [0.0, 0.5, 1.0, 1.96, 2.5758, 4.0, 6.0])
def test_the_hand_rolled_normal_tail_matches_scipy(z):
    assert _normal_two_sided(z) == pytest.approx(2 * norm.sf(abs(z)), rel=1e-12, abs=1e-18)


def test_the_z_test_agrees_with_an_uncorrected_chi_square():
    # z^2 == the chi-square statistic on the same 2x2 is an identity, so this
    # checks the whole computation and not just the p-value.
    result = two_proportion_test(100, 1000, 140, 1000)
    chi2, p, _, _ = chi2_contingency([[100, 900], [140, 860]], correction=False)
    assert result["z"] ** 2 == pytest.approx(chi2, rel=1e-10)
    assert result["p_value"] == pytest.approx(p, rel=1e-10)


def test_the_difference_is_treatment_minus_control():
    result = two_proportion_test(100, 1000, 140, 1000, "control", "treatment")
    assert result["difference"] == pytest.approx(0.04)
    assert result["relative_difference"] == pytest.approx(0.4)
    assert result["control"]["rate"] == pytest.approx(0.10)
    assert result["treatment"]["rate"] == pytest.approx(0.14)


def test_the_confidence_interval_brackets_the_difference():
    result = two_proportion_test(100, 1000, 140, 1000)
    low, high = result["ci95"]
    assert low < result["difference"] < high


def test_identical_arms_give_no_difference_and_p_of_one():
    result = two_proportion_test(120, 1000, 120, 1000)
    assert result["difference"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0)


def test_a_bigger_sample_at_the_same_rates_gives_a_smaller_p():
    small = two_proportion_test(10, 100, 14, 100)["p_value"]
    large = two_proportion_test(1000, 10_000, 1400, 10_000)["p_value"]
    assert large < small


def test_an_empty_arm_is_reported_not_crashed():
    result = two_proportion_test(0, 0, 14, 100)
    assert result["difference"] is None and "note" in result


def test_a_zero_rate_control_leaves_relative_difference_undefined():
    result = two_proportion_test(0, 500, 20, 500)
    assert result["relative_difference"] is None
    assert result["difference"] == pytest.approx(0.04)


def test_mann_whitney_finds_a_clear_shift_and_handles_empty():
    assert mann_whitney([1, 1, 2, 2, 1], [5, 5, 4, 5, 4])["p_value"] < 0.05
    assert mann_whitney([], [1, 2])["p_value"] is None


def test_bootstrap_is_deterministic_and_brackets_the_mean_difference():
    a, b = [1.0] * 40 + [2.0] * 40, [3.0] * 40 + [4.0] * 40
    first = bootstrap_mean_difference(a, b, samples=500, seed=7)
    assert first == bootstrap_mean_difference(a, b, samples=500, seed=7)
    assert first["mean_difference"] == pytest.approx(2.0)
    assert first["ci95"][0] <= 2.0 <= first["ci95"][1]
    assert bootstrap_mean_difference([], b) is None


def test_describe_summarises_a_sample():
    assert describe([])["n"] == 0
    summary = describe([1.0, 3.0, 2.0, 4.0])
    assert summary["n"] == 4 and summary["mean"] == pytest.approx(2.5)
    assert summary["median"] == pytest.approx(2.5)
    assert summary["min"] == 1.0 and summary["max"] == 4.0


# ------------------------------------------------------------- end to end

@pytest.fixture
def e1(tmp_path):
    """
    Two arms of four users. Treatment users all start watching a recommended
    movie; control users watch something we never recommended. A 60-minute
    window closes well before the last event, so nothing is right-censored.
    """
    control, treatment = ["1", "2", "3", "4"], ["5", "6", "7", "8"]
    lines = []
    for uid in control:
        lines.append(rec("10:00:00", uid, ["a", "b"]))
        lines.append(watch("10:05:00", uid, "zz"))          # miss
        lines.append(rate("10:06:00", uid, "a", 3))
    for uid in treatment:
        lines.append(rec("10:00:00", uid, ["a", "b"]))
        lines.append(watch("10:05:00", uid, "a"))           # hit
        lines.append(rate("10:06:00", uid, "a", 5))
    lines.append(rec("14:00:00", "999", ["a"]))             # moves the horizon out
    rows = [row(uid, "no_self_description") for uid in control]
    rows += [row(uid, "self_description") for uid in treatment]
    return snapshot(tmp_path, lines), log_rows(tmp_path, rows)


def test_analyse_separates_the_arms_and_tests_the_difference(e1):
    snap, directory = e1
    result = analyse(str(directory), snap, movies_path=False)
    assert result["experiment"] == "e1"
    assert result["control"] == "no_self_description"
    assert result["treatments"] == ["self_description"]
    arms = result["arms"]
    assert arms["no_self_description"]["hit_at_20"] == pytest.approx(0.0)
    assert arms["self_description"]["hit_at_20"] == pytest.approx(1.0)
    assert arms["self_description"]["users_enrolled"] == 4
    comparison = result["comparisons"]["self_description_vs_no_self_description"]
    assert comparison["hit_at_20"]["difference"] == pytest.approx(1.0)
    assert comparison["hit_at_20"]["p_value"] < 0.05


def test_analyse_picks_up_ratings_per_arm(e1):
    snap, directory = e1
    result = analyse(str(directory), snap, movies_path=False)
    rating = result["comparisons"]["self_description_vs_no_self_description"]["rating"]
    assert rating["no_self_description"]["mean"] == pytest.approx(3.0)
    assert rating["self_description"]["mean"] == pytest.approx(5.0)
    assert rating["bootstrap"]["mean_difference"] == pytest.approx(2.0)


def test_analyse_states_its_control_and_is_intention_to_treat(e1):
    snap, directory = e1
    result = analyse(str(directory), snap, movies_path=False)
    assert "intention-to-treat" in result["settings"]["analysis"]
    assert result["settings"]["stopping_rule"].startswith("fixed horizon")
    assert any("edge answered itself" in lim for lim in result["limitations"])


def test_an_explicit_control_arm_flips_the_sign(e1):
    snap, directory = e1
    result = analyse(str(directory), snap, control="self_description", movies_path=False)
    comparison = result["comparisons"]["no_self_description_vs_self_description"]
    assert comparison["hit_at_20"]["difference"] == pytest.approx(-1.0)


def test_an_unknown_control_arm_is_refused(e1):
    snap, directory = e1
    with pytest.raises(ValueError, match="control arm"):
        analyse(str(directory), snap, control="nope", movies_path=False)


def test_a_single_arm_cannot_be_compared(tmp_path):
    lines = [rec("10:00:00", "1", ["a"]), watch("10:05:00", "1", "a"),
             rec("14:00:00", "999", ["a"])]
    directory = log_rows(tmp_path, [row(1, "control")])
    with pytest.raises(ValueError, match="only the arm"):
        analyse(str(directory), snapshot(tmp_path, lines), movies_path=False)


def test_the_text_report_states_the_numbers_a_reader_needs(e1):
    snap, directory = e1
    text = format_report(analyse(str(directory), snap, movies_path=False))
    assert "Experiment: e1" in text
    assert "control = no_self_description" in text
    assert "Hit@20 difference" in text
    assert "95% CI" in text and "p=" in text
    assert "significant at 5%" in text
    assert "intention-to-treat" in text


# -------------------------------------------- regressions from the review

def test_the_bootstrap_stays_within_a_memory_budget_for_a_large_arm():
    # The naive (samples x n) draw needs samples*n*8 bytes -- 1.5 GB for an
    # arm of 20k observations, and a 24 h run produces five-figure arms. The
    # chunked version caps each draw at BOOTSTRAP_CHUNK_ELEMENTS.
    import numpy as np
    from pipeline.experiment import BOOTSTRAP_CHUNK_ELEMENTS
    a = list(np.zeros(20_000))
    b = list(np.ones(20_000))
    result = bootstrap_mean_difference(a, b, samples=200, seed=1)
    assert result["mean_difference"] == pytest.approx(1.0)
    per_chunk = max(1, min(200, BOOTSTRAP_CHUNK_ELEMENTS // 20_000))
    assert per_chunk * 20_000 <= BOOTSTRAP_CHUNK_ELEMENTS


def test_the_bootstrap_is_still_deterministic_after_chunking():
    a, b = [1.0, 2.0, 3.0] * 40, [2.0, 3.0, 4.0] * 40
    first = bootstrap_mean_difference(a, b, samples=777, seed=3)
    assert first == bootstrap_mean_difference(a, b, samples=777, seed=3)
    assert first["ci95"][0] <= first["mean_difference"] <= first["ci95"][1]


def test_chunking_does_not_truncate_the_requested_sample_count():
    # A chunk size that does not divide `samples` must still produce exactly
    # `samples` draws, or np.percentile reads uninitialised memory from the
    # tail of the preallocated array. Arms of 1.5M force per_chunk to 2, so
    # samples=5 straddles a chunk boundary.
    import numpy as np
    a, b = list(np.zeros(1_500_000)), list(np.ones(1_500_000))
    result = bootstrap_mean_difference(a, b, samples=5, seed=0)
    assert result["samples"] == 5
    # Every draw must be exactly 1.0, so an uninitialised tail would show up
    # as a percentile far from 1.
    assert result["ci95"] == [pytest.approx(1.0), pytest.approx(1.0)]


def test_describe_keeps_one_schema_whether_or_not_there_are_observations():
    assert sorted(describe([])) == sorted(describe([1.0, 2.0]))
    empty = describe([])
    assert empty["min"] is None and empty["max"] is None


def test_an_arm_named_like_a_statistic_is_refused_at_config_time():
    # Otherwise the arm's counts are silently replaced by the statistic and
    # the corruption only shows up after the window has been spent.
    from serving.experiments import RESERVED_VARIANT_NAMES, parse_variants
    assert "z" in RESERVED_VARIANT_NAMES and "p_value" in RESERVED_VARIANT_NAMES
    for bad in ("z", "p_value", "difference", "bootstrap", "mann_whitney"):
        with pytest.raises(ValueError, match="reserved name"):
            parse_variants(f"{bad}:50,other:50")
    assert parse_variants("control:50,treatment:50")[0][0] == "control"


def test_every_result_key_the_report_uses_is_reserved():
    # Keeps the guard honest: anything two_proportion_test adds next to the
    # arm names has to be in the reserved set.
    from serving.experiments import RESERVED_VARIANT_NAMES
    result = two_proportion_test(10, 100, 20, 100, "control", "treatment")
    added = set(result) - {"control", "treatment"}
    assert added <= RESERVED_VARIANT_NAMES, added - RESERVED_VARIANT_NAMES
