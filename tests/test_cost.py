"""Tests for pipeline/cost.py (W7: online cost evaluation)."""

import importlib.util
import json

import pytest

from pipeline import cost
from pipeline.parsing import RecommendationEvent, WatchEvent


def rec(ts, user, movies, status=200):
    return RecommendationEvent(timestamp=ts, user_id=user, server="s:8082",
                               status=status, results=tuple(movies), response_time_ms=5.0)


def watch(ts, user, movie, minute=0):
    return WatchEvent(timestamp=ts, user_id=user, movie_id=movie, minute=minute)


COSTS = {"a+1999": 0.10, "b+2000": 0.25, "c+2001": 1.00}


class TestLoadLicenseCosts:
    def test_reads_license_cost_per_movie(self, tmp_path):
        path = tmp_path / "movies.jsonl"
        path.write_text(
            json.dumps({"id": "a+1999", "license_cost": 0.1}) + "\n"
            + json.dumps({"id": "b+2000", "license_cost": "0.25"}) + "\n")
        assert cost.load_license_costs(str(path)) == {"a+1999": 0.1, "b+2000": 0.25}

    def test_skips_records_without_a_usable_cost(self, tmp_path):
        """Movie metadata is incomplete for some titles; those must not become $0."""
        path = tmp_path / "movies.jsonl"
        path.write_text(
            json.dumps({"id": "a+1999", "license_cost": None}) + "\n"
            + json.dumps({"id": "b+2000", "license_cost": "free"}) + "\n"
            + json.dumps({"id": "c+2001"}) + "\n"
            + json.dumps({"license_cost": 1.0}) + "\n"          # no id
            + "not json\n"
            + "\n"
            + json.dumps({"id": "d+2002", "license_cost": 0.5}) + "\n")
        assert cost.load_license_costs(str(path)) == {"d+2002": 0.5}

    def test_missing_file_is_not_an_error(self, tmp_path):
        assert cost.load_license_costs(str(tmp_path / "nope.jsonl")) == {}

    def test_rejects_non_finite_negative_and_implausible_costs(self, tmp_path):
        path = tmp_path / "movies.jsonl"
        rows = [{"id": "nan", "license_cost": "NaN"}, {"id": "inf", "license_cost": "Infinity"},
                {"id": "ninf", "license_cost": "-inf"}, {"id": "neg", "license_cost": -1000},
                {"id": "bool", "license_cost": True}, {"id": "huge", "license_cost": 1e308},
                {"id": "list", "license_cost": [1]}, {"id": "none", "license_cost": None},
                {"id": "zero", "license_cost": 0}, {"id": "ok", "license_cost": "12.5"}]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        stats = {}
        assert cost.load_license_costs(str(path), stats=stats) == {"zero": 0.0, "ok": 12.5}
        assert stats == {"loaded": 2, "missing_cost": 1, "invalid_cost": 7}


class TestEvaluateCostOutput:
    def test_poison_costs_never_reach_the_json(self, tmp_path):
        movies = tmp_path / "movies.jsonl"
        movies.write_text(
            json.dumps({"id": "a+1999", "license_cost": "NaN"}) + "\n"
            + json.dumps({"id": "b+2000", "license_cost": -5}) + "\n"
            + json.dumps({"id": "c+2001", "license_cost": 2.0}) + "\n")
        snap = tmp_path / "snap.jsonl"
        snap.write_text("".join(
            f"2026-10-25T10:0{i},101,GET /data/m/{m}/0.mpg\n"
            for i, m in enumerate(["a+1999", "b+2000", "c+2001"])))
        out_path = tmp_path / "out.json"
        summary = cost.evaluate_cost(output=str(out_path), movies_path=str(movies),
                                     snapshots=[str(snap)])
        loaded = json.loads(out_path.read_text(), parse_constant=lambda c: pytest.fail(c))
        assert loaded["license"]["total_cost_usd"] == 2.0
        assert loaded["unpriced_plays"] == 2
        assert summary["license_cost_inputs"]["invalid_cost"] == 2
        assert summary["license_cost_inputs"]["loaded"] == 1


class TestSummarize:
    def test_counts_and_prices_each_play_once(self):
        """Later minute segments of the same film are the same play."""
        events = [
            watch("2026-10-01T10:00:00", "u1", "a+1999", 0),
            watch("2026-10-01T10:01:00", "u1", "a+1999", 1),
            watch("2026-10-01T10:02:00", "u1", "a+1999", 2),
            watch("2026-10-01T11:00:00", "u1", "b+2000", 0),
        ]
        out = cost.summarize(events, COSTS)
        assert out["plays"] == 2
        assert out["license"]["total_cost_usd"] == pytest.approx(0.35)

    def test_same_movie_by_different_users_counts_twice(self):
        events = [
            watch("2026-10-01T10:00:00", "u1", "c+2001"),
            watch("2026-10-01T10:00:00", "u2", "c+2001"),
        ]
        out = cost.summarize(events, COSTS)
        assert out["plays"] == 2
        assert out["license"]["total_cost_usd"] == pytest.approx(2.00)

    def test_play_after_our_recommendation_is_attributed(self):
        events = [
            rec("2026-10-01T10:00:00", "u1", ["a+1999", "b+2000"]),
            watch("2026-10-01T10:30:00", "u1", "a+1999"),
        ]
        out = cost.summarize(events, COSTS)
        assert out["license"]["attributed_plays"] == 1
        assert out["license"]["attributed_cost_usd"] == pytest.approx(0.10)

    def test_play_not_in_the_list_is_counted_but_not_attributed(self):
        events = [
            rec("2026-10-01T10:00:00", "u1", ["a+1999"]),
            watch("2026-10-01T10:30:00", "u1", "c+2001"),
        ]
        out = cost.summarize(events, COSTS)
        assert out["plays"] == 1
        assert out["license"]["total_cost_usd"] == pytest.approx(1.00)
        assert out["license"]["attributed_plays"] == 0
        assert out["license"]["attributed_cost_usd"] == 0.0

    def test_play_before_the_recommendation_is_not_attributed(self):
        """Attribution must not run backwards in time."""
        events = [
            watch("2026-10-01T09:00:00", "u1", "a+1999"),
            rec("2026-10-01T10:00:00", "u1", ["a+1999"]),
        ]
        out = cost.summarize(sorted(events, key=lambda e: e.timestamp), COSTS)
        assert out["license"]["attributed_plays"] == 0

    def test_play_outside_the_window_is_not_attributed(self):
        events = [
            rec("2026-10-01T10:00:00", "u1", ["a+1999"]),
            watch("2026-10-03T10:00:00", "u1", "a+1999"),   # 48h later
        ]
        out = cost.summarize(events, COSTS, window_hours=24.0)
        assert out["license"]["attributed_plays"] == 0

    def test_only_the_most_recent_list_attributes(self):
        """A film dropped from the newer list no longer counts as ours."""
        events = [
            rec("2026-10-01T10:00:00", "u1", ["a+1999"]),
            rec("2026-10-01T11:00:00", "u1", ["b+2000"]),
            watch("2026-10-01T12:00:00", "u1", "a+1999"),
        ]
        out = cost.summarize(events, COSTS)
        assert out["license"]["attributed_plays"] == 0

    def test_non_200_responses_do_not_attribute(self):
        events = [
            rec("2026-10-01T10:00:00", "u1", [], status=500),
            watch("2026-10-01T10:30:00", "u1", "a+1999"),
        ]
        out = cost.summarize(events, COSTS)
        assert out["recommendation_requests"] == 1
        assert out["successful_requests"] == 0
        assert out["license"]["attributed_plays"] == 0

    def test_movies_without_a_price_are_reported_separately(self):
        """An unpriced play must be visible, not silently charged as $0."""
        events = [watch("2026-10-01T10:00:00", "u1", "unknown+1990")]
        out = cost.summarize(events, COSTS)
        assert out["plays"] == 1
        assert out["unpriced_plays"] == 1
        assert out["priced_plays"] == 0
        assert out["license"]["total_cost_usd"] == 0.0

    def test_cost_per_1k_requests(self):
        events = [rec("2026-10-01T10:00:00", f"u{i}", ["a+1999"]) for i in range(100)]
        events.append(watch("2026-10-01T10:30:00", "u0", "a+1999"))
        out = cost.summarize(events, COSTS)
        # $0.10 over 100 requests -> $1.00 per 1,000
        assert out["license"]["cost_per_1k_requests_usd"] == pytest.approx(1.0)

    def test_llm_cost_is_reported_as_zero_with_a_reason(self):
        out = cost.summarize([], COSTS)
        assert out["llm"]["cost_usd"] == 0.0
        assert out["llm"]["tokens"] == 0
        assert out["llm"]["note"]

    def test_empty_stream_does_not_divide_by_zero(self):
        out = cost.summarize([], COSTS)
        assert out["plays"] == 0
        assert out["license"]["mean_cost_per_play_usd"] == 0.0
        assert out["license"]["cost_per_1k_requests_usd"] == 0.0
        assert out["license"]["attributed_share_of_cost"] == 0.0

    def test_unparseable_timestamps_do_not_crash_attribution(self):
        events = [
            rec("not-a-date", "u1", ["a+1999"]),
            watch("2026-10-01T10:00:00", "u1", "a+1999"),
        ]
        out = cost.summarize(events, COSTS)
        assert out["plays"] == 1
        assert out["license"]["attributed_plays"] == 0

    def test_top_movies_are_ranked_by_spend(self):
        events = [
            watch("2026-10-01T10:00:00", "u1", "a+1999"),
            watch("2026-10-01T10:00:00", "u2", "c+2001"),
            watch("2026-10-01T10:00:00", "u3", "c+2001"),
        ]
        out = cost.summarize(events, COSTS)
        assert out["top_movies_by_cost"][0]["movie_id"] == "c+2001"
        assert out["top_movies_by_cost"][0]["plays"] == 2


@pytest.mark.skipif(
    importlib.util.find_spec("pipeline.snapshot") is None,
    reason="snapshot reading lands with the W6 telemetry work")
class TestSnapshotReader:
    """W7 can read a frozen snapshot instead of live Kafka, so the number is
    reproducible and does not need the tunnel."""

    def test_reads_plain_and_gzipped_snapshots(self, tmp_path):
        import gzip
        lines = [
            "2026-10-25T10:00:00,101,recommendation request s:8082, status 200, "
            "result: a+1999,b+2000, 12 ms",
            "2026-10-25T10:05:00,101,GET /data/m/a+1999/0.mpg",
        ]
        plain = tmp_path / "snap.jsonl"
        plain.write_text("\n".join(lines) + "\n")
        gz = tmp_path / "snap2.jsonl.gz"
        with gzip.open(gz, "wt") as f:
            f.write("2026-10-25T11:00:00,202,GET /data/m/c+2001/0.mpg\n")

        events = cost.read_events_from_snapshot([str(plain), str(gz)])
        assert len(events) == 3
        # sorted by timestamp regardless of file order
        assert [e.timestamp for e in events] == sorted(e.timestamp for e in events)

    def test_snapshot_events_price_correctly(self, tmp_path):
        snap = tmp_path / "snap.jsonl"
        snap.write_text(
            "2026-10-25T10:00:00,101,recommendation request s:8082, status 200, "
            "result: a+1999, 12 ms\n"
            "2026-10-25T10:05:00,101,GET /data/m/a+1999/0.mpg\n"
            "2026-10-25T10:06:00,101,GET /data/m/a+1999/1.mpg\n")
        out = cost.summarize(cost.read_events_from_snapshot([str(snap)]), COSTS)
        assert out["plays"] == 1                      # minute segments deduplicated
        assert out["license"]["attributed_plays"] == 1
        assert out["license"]["total_cost_usd"] == pytest.approx(0.10)

    def test_unparseable_lines_are_skipped(self, tmp_path):
        snap = tmp_path / "snap.jsonl"
        snap.write_text("garbage\n\n2026-10-25T10:05:00,101,GET /data/m/a+1999/0.mpg\n")
        assert len(cost.read_events_from_snapshot([str(snap)])) == 1
