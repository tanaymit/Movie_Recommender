"""Kafka line parser: every event type plus malformed lines (pipeline/parsing.py)."""

import pytest

from pipeline.parsing import (AccountEvent, RateEvent, RecommendationEvent, WatchEvent,
                              parse_line)


def test_watch_line():
    assert parse_line("2026-09-27T18:04:25,202993,GET /data/m/schindlers+list+1993/195.mpg") == \
        WatchEvent("2026-09-27T18:04:25", "202993", "schindlers+list+1993", 195)


def test_rate_line():
    assert parse_line("2026-09-27T18:04:27,68291,GET /rate/pulp+fiction+1994=9") == \
        RateEvent("2026-09-27T18:04:27", "68291", "pulp+fiction+1994", 9)


def test_rate_line_with_fractional_seconds_and_bytes():
    event = parse_line(b"2026-09-27T21:21:51.304,5,GET /rate/heat+1995=10\n")
    assert event == RateEvent("2026-09-27T21:21:51.304", "5", "heat+1995", 10)


def test_account_line():
    assert parse_line("2026-09-27T18:04:27,42,GET /create_account") == \
        AccountEvent("2026-09-27T18:04:27", "42")


def test_recommendation_line_success():
    line = ("2026-09-27T18:04:27,42,recommendation request 17645-team24.isri.cmu.edu:8082, "
            "status 200, result: heat+1995, ronin+1998, alien+1979, 37 ms")
    event = parse_line(line)
    assert isinstance(event, RecommendationEvent)
    assert event.status == 200
    assert event.server == "17645-team24.isri.cmu.edu:8082"
    assert event.results == ("heat+1995", "ronin+1998", "alien+1979")
    assert event.response_time_ms == 37.0


def test_recommendation_line_error_has_no_results():
    line = ("2026-09-27T18:04:27,42,recommendation request 17645-team24.isri.cmu.edu:8082, "
            "status 0, result: java.net.SocketTimeoutException: Read timed out, 800 ms")
    event = parse_line(line)
    assert event.status == 0 and event.results == ()


@pytest.mark.parametrize("line", [
    "",
    "   ",
    None,
    12345,
    "garbage",
    "2026-09-27T18:04:27,68291,GET /rate/pulp+fiction+1994=11",     # rating out of 1-10
    "2026-09-27T18:04:27,68291,GET /rate/pulp+fiction+1994=0",
    "2026-09-27T18:04:27,68291,GET /rate/pulp+fiction+1994=",
    "2026-09-27T18:04:27,abc,GET /rate/pulp+fiction+1994=5",        # non-numeric user
    "yesterday,68291,GET /rate/pulp+fiction+1994=5",                # bad timestamp
    "2026-09-27T18:04:25,1,GET /data/m/heat+1995/-3.mpg",           # negative minute
    "2026-09-27T18:04:25,1,GET /data/m/heat+1995/x.mpg",
    "2026-09-27T18:04:25,1,GET /data/m//3.mpg",                     # empty movie id
    "2026-09-27T18:04:25,1,GET /data/m/a/b/3.mpg",                  # slash in movie id
    "2026-09-27T18:04:25,1,POST /rate/heat+1995=5",
    "2026-09-27T18:04:25,1,GET /create_account?x=1",
])
def test_malformed_lines_return_none(line):
    assert parse_line(line) is None


@pytest.mark.parametrize("line", [
    "2026-13-45T99:99:99,1,GET /rate/heat+1995=5",                  # matches the shape, not a date
    "2026-02-30T10:00:00,1,GET /data/m/heat+1995/3.mpg",
    "2026-10-01T24:00:00,1,GET /create_account",
    "２０２６-10-01T10:00:00,1,GET /rate/heat+1995=5",  # fullwidth year
    "2026-10-01T10:00:00,１２,GET /rate/heat+1995=5",          # fullwidth user
    "2026-10-01T10:00:00,1,GET /rate/heat+1995=５",                # fullwidth rating
    "2026-10-01T10:00:00,1,GET /data/m/heat+1995/٣.mpg",          # Arabic-Indic minute
])
def test_impossible_timestamps_and_non_ascii_digits_rejected(line):
    assert parse_line(line) is None


def test_oversized_line_rejected_and_counted():
    from pipeline import parsing
    ids = ",".join("m%d" % i for i in range(20))
    ok = f"2026-10-20T10:00:00,1,recommendation request s1, status 200, result: {ids}, 5 ms"
    assert parsing.parse_line(ok) is not None
    before = parsing.OVERSIZE_LINES[0]
    huge = ("2026-10-20T10:00:00,1,recommendation request x"
            + ", status 200, result: a" * 8000 + "!")
    assert len(huge) > parsing.MAX_LINE_CHARS
    assert parsing.parse_line(huge) is None
    assert parsing.OVERSIZE_LINES[0] == before + 1


def test_recommendation_parse_is_linear_on_hostile_line(monkeypatch):
    import time
    from pipeline import parsing
    monkeypatch.setattr(parsing, "MAX_LINE_CHARS", 10**9)   # bypass the cap: test the regex itself
    line = ("2026-10-20T10:00:00,1,recommendation request x"
            + ", status 200, result: a" * 8000 + "!")
    t = time.perf_counter()
    assert parsing.parse_line(line) is None
    assert time.perf_counter() - t < 0.5


def test_recommendation_latency_forms():
    from pipeline.parsing import parse_line
    base = "2026-10-20T10:00:00,1,recommendation request s1, status 200, result: a, b, "
    for tail, ms in (("12 ms", 12.0), ("12ms", 12.0), ("12.5", 12.5), ("7  ms  ", 7.0)):
        e = parse_line(base + tail)
        assert e.results == ("a", "b") and e.response_time_ms == ms
    for tail in ("ms", "-3 ms", "1e3 ms", "abc"):
        assert parse_line(base + tail) is None
