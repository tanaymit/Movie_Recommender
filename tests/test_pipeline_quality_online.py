import json
from pathlib import Path
from argparse import Namespace

import pytest

from pipeline.quality import Profile, compare, run
from pipeline.online import evaluate, timestamp
from pipeline.snapshot import log_lines, json_records
from pipeline.validation import movie_record, user_record, recommendation_errors
from serving.app import create_app
from tests.test_serving_app import CONFIG, FakeModel
from serving.model_loader import Recommender, BASELINE_RECOMMENDATIONS


def rec(t, uid=1, movie="a", status=200):
    return f"2026-10-24T{t},{uid},recommendation request vm:8082, status {status}, result: {movie}, 5ms"


def watch(t, uid=1, movie="a", minute=1):
    return f"2026-10-24T{t},{uid},GET /data/m/{movie}/{minute}.mpg"


def log(tmp_path, lines):
    p = tmp_path / "events.log"
    p.write_text("\n".join(lines) + "\n")
    return [str(p)]


def test_optional_bad_fields_and_invalid_ids():
    raw = {"user_id": 1, "age": -4, "self_description_likes": ["action"]}
    clean, errors = user_record(raw)
    assert clean["age"] is None and clean["self_description_likes"] is None
    assert set(errors) == {"age", "self_description_likes"}
    assert raw["age"] == -4
    assert user_record({"user_id": True})[0] is None
    clean, errors = movie_record({"id": "a", "genres": [3], "cost": float("nan")})
    assert clean["genres"] == [] and clean["cost"] is None
    assert set(errors) == {"genres.item", "cost"}
    assert movie_record({"id": "bad/id"})[0] is None
    assert "cost.missing" in movie_record({"id": "a", "genres": []})[1]


@pytest.mark.parametrize(
    "ids", [[], ["a"] * 2, ["a b"], ["bad/id"], ["a"] * 21, [None]]
)
def test_bad_recommendations(ids):
    assert recommendation_errors(ids)


def profile(ages):
    p = Profile("users")
    for age in ages:
        p.add({"user_id": 1, "age": age})
    return p.report()


def test_drift_and_sample_guard():
    a, b = profile([20] * 100), profile([70] * 100)
    row = next(r for r in compare(a, b) if r["feature"] == "age_decade")
    assert row["total_variation"] == 1 and row["status"] == "drift"
    assert all(r["status"] == "ok" for r in compare(a, a))
    assert all(r["status"] == "insufficient_data" for r in compare(a, profile([70])))
    with pytest.raises(ValueError):
        compare(a, {"kind": "movies"})


def test_quality_invalid_events_and_response_distribution():
    p = Profile("kafka")
    for line in [
        rec("10:00:00"),
        rec("10:01:00", movie="a,a"),
        "broken",
        watch("10:02:00"),
    ]:
        p.add(line)
    r = p.report()
    assert r["records"] == 4 and r["rejected"] == 2
    assert r["features"]["recommended_movie"] == {"a": 1}


def test_quality_writes_report_before_failing(tmp_path):
    inputs = log(tmp_path, ["broken"])
    out = tmp_path / "report.json"
    args = Namespace(
        kind="kafka",
        input=inputs,
        output=str(out),
        reference=None,
        threshold=0.2,
        min_samples=100,
        max_error_rate=0,
        fail_on_drift=False,
    )
    with pytest.raises(SystemExit):
        run(args)
    assert json.loads(out.read_text())["rejected"] == 1


def test_online_dedup_order_censor_and_window(tmp_path):
    lines = [
        rec("10:00:00"),
        watch("10:05:00"),
        watch("10:05:00"),
        rec("10:00:00"),
        rec("10:00:00", uid=2),
        watch("10:05:00", uid=2, movie="b"),
        rec("11:00:00", uid=3),
        watch("11:01:00", uid=3),
    ]
    r = evaluate(log(tmp_path, list(reversed(lines))))
    assert r["value"] == 0.5
    assert r["counts"]["eligible_requests"] == 2
    assert r["counts"]["right_censored_requests"] == 1
    assert r["ingestion"]["duplicate_requests"] == 1
    assert r["ingestion"]["duplicate_watch_starts"] == 1
    assert r["settings"]["request_start"] == "2026-10-24T10:00:00"


def test_failed_new_request_stops_previous_attribution(tmp_path):
    r = evaluate(
        log(
            tmp_path,
            [
                rec("10:00:00"),
                rec("10:03:00", status=500),
                watch("10:04:00"),
                watch("11:01:00", uid=3),
            ],
        )
    )
    assert r["value"] == 0
    assert r["counts"]["failed_or_invalid_requests"] == 1


def test_tied_requests_excluded_and_minute_one_required(tmp_path):
    r = evaluate(
        log(
            tmp_path,
            [
                rec("10:00:00"),
                rec("10:00:00", movie="b"),
                watch("10:01:00"),
                rec("10:00:00", uid=2),
                watch("10:01:00", uid=2, minute=15),
                watch("11:01:00", uid=3),
            ],
        )
    )
    assert r["counts"]["ambiguous_requests"] == 2
    assert r["value"] == 0


def test_no_eligible_is_null_not_zero(tmp_path):
    paths = log(tmp_path, [rec("10:00:00"), watch("10:01:00")])
    assert evaluate(paths)["value"] is None
    with pytest.raises(ValueError):
        evaluate(paths, observation_end="2026-10-24T12:00:00")
    with pytest.raises(ValueError):
        timestamp("2026-10-24T10:00:00Z")


def test_snapshots_decode_wrapped_rows_and_errors(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text(json.dumps([1, 2, rec("10:00:00"), None]) + "\n[broken\n")
    assert list(log_lines([p])) == [rec("10:00:00"), ""]
    p.write_text('{"state":"ok","data":{"user_id":1}}\ninvalid\n')
    assert list(json_records(p)) == [{"user_id": 1}, None]


def test_http_output_boundary_keeps_service_available(caplog):
    r = Recommender(FakeModel(), "fake")
    r.recommend_with_route = lambda *a, **k: (["bad/id", "a", "a"], "known")
    client = create_app(r, CONFIG).test_client()
    response = client.get("/recommend/1")
    assert response.status_code == 200
    assert response.text.split(",") == BASELINE_RECOMMENDATIONS[:20]
    assert "Recommendation schema" in caplog.text


def test_capture_frozen_offsets_and_retention(tmp_path):
    from types import SimpleNamespace
    from kafka import TopicPartition
    from pipeline.telemetry import capture

    tp = TopicPartition("test", 0)

    class Consumer:
        pos = 0

        def partitions_for_topic(self, topic):
            return {0}

        def assign(self, tps):
            pass

        def end_offsets(self, tps):
            return {tp: 12}

        def beginning_offsets(self, tps):
            return {tp: 10}

        def seek(self, t, p):
            self.pos = p

        def position(self, t):
            return self.pos

        def pause(self, t):
            pass

        def poll(self, **kw):
            self.pos = 14
            return {
                tp: [
                    SimpleNamespace(offset=n, timestamp=n, value=b"log")
                    for n in range(10, 14)
                ]
            }

    output = tmp_path / "capture.jsonl.gz"
    result = capture(Consumer(), "test", 100, output)
    assert result["complete"]
    assert result["partitions"]["0"]["start_offset"] == 10
    assert result["partitions"]["0"]["records"] == 2
    assert list(log_lines([output])) == ["log", "log"]
    with pytest.raises(ValueError):
        capture(Consumer(), "test", 100, output)


def test_capture_failure_never_publishes_complete_snapshot(tmp_path):
    from kafka import TopicPartition
    from pipeline.telemetry import capture

    tp = TopicPartition("test", 0)

    class Consumer:
        def partitions_for_topic(self, t):
            return {0}

        def assign(self, t):
            pass

        def end_offsets(self, t):
            return {tp: 1}

        def beginning_offsets(self, t):
            return {tp: 0}

        def seek(self, *a):
            pass

        def poll(self, **kw):
            raise OSError("connection lost")

    output = tmp_path / "capture.jsonl.gz"
    with pytest.raises(OSError):
        capture(Consumer(), "test", 100, output)
    assert not output.exists()
    assert not json.loads(Path(str(output) + ".manifest.json").read_text())["complete"]


def test_live_license_cost_alias():
    cleaned, errors = movie_record({"id": "a", "genres": [], "license_cost": 0.36})
    assert cleaned["cost"] == 0.36 and not errors


def test_oversized_numeric_event_is_rejected():
    p = Profile("kafka")
    p.add(watch("10:00:00", minute="9" * 5000))
    assert p.report()["rejected"] == 1


def test_extreme_cost_is_an_error_not_a_crash():
    cleaned, errors = movie_record({"id": "a", "genres": [], "cost": 10**1000})
    assert cleaned["cost"] is None and "cost" in errors


@pytest.mark.parametrize("uid", [0, "0001", "9" * 100])
def test_ingest_parser_rejects_bad_user_id(uid):
    from pipeline.parsing import parse_line

    assert parse_line(watch("10:00:00", uid=uid)) is None


def test_service_route_drift_from_stdout(tmp_path):
    from pipeline.snapshot import service_records

    p = tmp_path / "service.log"
    p.write_text(
        'INFO normal startup\nINFO DQ {"route":"cold_start","model_version":"v1","recommendation_count":20}\nINFO DQ broken\n'
    )
    current = Profile("service")
    for row in service_records(p):
        current.add(row)
    assert current.report()["rejected"] == 1
    assert current.report()["features"]["route"] == {"cold_start": 1}
    a, b = Profile("service"), Profile("service")
    for _ in range(100):
        a.add({"route": "known", "model_version": "v1", "recommendation_count": 20})
        b.add(
            {
                "route": "cold_start_popular",
                "model_version": "v1",
                "recommendation_count": 20,
            }
        )
    assert (
        next(r for r in compare(a.report(), b.report()) if r["feature"] == "route")[
            "status"
        ]
        == "drift"
    )


def test_unknown_movie_from_model_falls_back():
    model = FakeModel()
    model.movie2idx = {"valid": 0}
    r = Recommender(model, "fake")
    response = create_app(r, CONFIG).test_client().get("/recommend/1")
    assert response.text.split(",") == BASELINE_RECOMMENDATIONS[:20]


def test_kafka_status_zero_is_connection_failure_not_schema_error():
    p = Profile("kafka")
    p.add(rec("10:00:00", status=0))
    assert p.report()["rejected"] == 0
    assert p.report()["features"]["response_status"] == {"0": 1}


STRAY = "2099-01-01T00:00:00,9,GET /create_account"


def _stray_base():
    # r1 has a hit and a complete window; r2 is right-censored (window runs past the last event).
    return [rec("10:00:00"), watch("10:05:00"), rec("12:30:00", uid=2)]


def test_stray_future_event_does_not_move_observation_end(tmp_path):
    clean = evaluate(log(tmp_path, _stray_base()))
    assert clean["value"] == 1.0 and clean["counts"]["right_censored_requests"] == 1
    dirty = evaluate(log(tmp_path, _stray_base() + [STRAY]))
    assert dirty["value"] == 1.0
    assert dirty["counts"] == clean["counts"]
    assert dirty["ingestion"]["excluded_future_events"] == 1
    assert dirty["settings"]["observation_end"] == clean["settings"]["observation_end"]
    assert "excluded_future_events" not in clean["ingestion"]


def test_stray_future_request_is_dropped_too(tmp_path):
    stray_req = "2099-01-01T00:00:00,1,recommendation request vm:8082, status 200, result: a, 5ms"
    r = evaluate(log(tmp_path, _stray_base() + [stray_req, STRAY]))
    assert r["ingestion"]["excluded_future_events"] == 2
    assert r["counts"]["requests_in_period"] == 2 and r["value"] == 1.0


def test_large_future_group_or_disabled_check_is_kept(tmp_path):
    many = [f"2099-01-01T00:00:{i:02d},9,GET /create_account" for i in range(20)]
    r = evaluate(log(tmp_path, _stray_base() + many))
    assert "excluded_future_events" not in r["ingestion"]       # 20 events: real traffic, not stray
    r = evaluate(log(tmp_path, _stray_base() + [STRAY]), stray_gap_hours=None)
    assert r["counts"]["right_censored_requests"] == 0


def test_explicit_observation_end_beyond_plausible_events_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        evaluate(log(tmp_path, _stray_base() + [STRAY]), observation_end="2098-01-01T00:00:00")


def _watch_profile(movies):
    p = Profile("kafka")
    for i, m in enumerate(movies):
        p.add(f"2026-10-24T10:00:00,{i % 50 + 1},GET /data/m/{m}/1.mpg")
    return p.report()


def _zipf_movies(n, seed, catalog=3000):
    import numpy as np
    rng = np.random.default_rng(seed)
    w = 1.0 / np.arange(1, catalog + 1) ** 0.9
    return [f"m{i}" for i in rng.choice(catalog, size=n, p=w / w.sum())]


@pytest.mark.parametrize("n", [500, 2000])
def test_random_halves_of_one_log_do_not_flag_drift(n):
    """High-cardinality TV is biased upward at small n: a fixed 0.2 cut used to flag this."""
    movies = _zipf_movies(2 * n, seed=n)
    a, b = _watch_profile(movies[:n]), _watch_profile(movies[n:])
    row = next(r for r in compare(a, b) if r["feature"] == "watched_movie")
    assert row["total_variation"] >= 0.2          # raw distance alone would have alarmed
    assert row["status"] == "ok"
    assert row["noise_p99"] >= row["expected_tv_if_no_drift"] > 0
    assert all(r["status"] == "ok" for r in compare(a, b))


def test_genuine_shift_in_high_cardinality_feature_still_flags():
    a = _watch_profile(_zipf_movies(2000, seed=1))
    shifted = [f"m{(int(m[1:]) + 40) % 3000}" for m in _zipf_movies(2000, seed=2)]   # popularity moved
    row = next(r for r in compare(a, _watch_profile(shifted)) if r["feature"] == "watched_movie")
    assert row["status"] == "drift" and row["total_variation"] > row["noise_p99"] + 0.02


def test_rate_drift_uses_noise_floor_and_is_deterministic():
    def rates(rejected, total=400):
        p = Profile("users")
        p.total, p.rejected, p.affected = total, rejected, rejected
        return p.report()
    row = lambda x, y: next(r for r in compare(rates(x), rates(y)) if r["feature"] == "rejected_rate")
    assert row(40, 200)["status"] == "drift"
    assert row(40, 44)["status"] == "ok"
    assert row(40, 200) == row(40, 200)
