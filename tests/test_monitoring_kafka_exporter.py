"""Kafka exporter: pure parsing / classification / window logic. No network."""

import math
import re
import time

import pytest

from monitoring.kafka_exporter.parsing import (MALFORMED, MAX_LINE_BYTES, OVERSIZE,
                                               PersonalizationWindow, classify, error_reason,
                                               event_time_seconds, lenient_recommendation,
                                               status_label)

HOST = "17645-team24.isri.cmu.edu:8082"
REFUSED_LINE = (
    "2026-10-22T03:39:40.079594951,9365,recommendation request " + HOST + ", status 0, "
    "result: java.net.ConnectException: Connection refused: "
    "17645-team24.isri.cmu.edu/128.2.221.10:8082, 1 ms"
)
RESET_LINE = (
    "2026-10-22T03:39:41.5,9366,recommendation request " + HOST + ", status 0, "
    "result: java.net.SocketException: Connection reset, 39 ms"
)
TIMEOUT_LINE = (
    "2026-10-22T03:39:42,9367,recommendation request " + HOST + ", status 0, "
    "result: java.net.SocketTimeoutException: Read timed out, 800 ms"
)
OK_LINE = (
    "2026-10-22T03:40:00.123456789,42,recommendation request " + HOST + ", status 200, "
    "result: heat+1995, ronin+1998, alien+1979, 87 ms"
)


def test_status_200_line():
    obs = classify(OK_LINE)
    assert obs.type == "recommendation"
    assert obs.status == "200"
    assert obs.latency_ms == 87.0
    assert obs.results == ("heat+1995", "ronin+1998", "alien+1979")
    assert obs.reason is None
    assert obs.event_time == pytest.approx(event_time_seconds("2026-10-22T03:40:00.123456"))


def test_status_0_connection_refused():
    obs = classify(REFUSED_LINE)
    assert (obs.type, obs.status, obs.reason, obs.latency_ms) == (
        "recommendation", "0", "refused", 1.0)
    assert obs.results is None


def test_status_0_connection_reset():
    obs = classify(RESET_LINE)
    assert (obs.status, obs.reason, obs.latency_ms) == ("0", "reset", 39.0)


def test_status_0_timeout():
    assert classify(TIMEOUT_LINE).reason == "timeout"


def test_http_error_status_is_other():
    line = ("2026-10-22T03:39:42,1,recommendation request " + HOST
            + ", status 500, result: Internal Server Error, 12 ms")
    obs = classify(line)
    assert (obs.status, obs.reason) == ("500", "other")


def test_failure_without_latency_still_counts_as_request():
    # parse_line needs a latency; the lenient fallback must still see the failure.
    line = ("2026-10-22T03:39:42,1,recommendation request " + HOST
            + ", status 0, result: java.net.ConnectException: Connection refused")
    obs = classify(line)
    assert (obs.type, obs.status, obs.reason, obs.latency_ms) == (
        "recommendation", "0", "refused", None)


def test_watch_rate_account():
    assert classify("2026-10-22T03:39:40,1,GET /data/m/heat+1995/12.mpg").type == "watch"
    rate = classify(b"2026-10-22T03:39:40,1,GET /rate/heat+1995=4")
    assert (rate.type, rate.rating) == ("rate", 4)
    assert classify("2026-10-22T03:39:40,1,GET /create_account").type == "create_account"


@pytest.mark.parametrize("line", [
    "", "   ", "garbage", None, 12345, b"\xff\xfe\x00",
    "2026-10-22T03:39:40,1,GET /rate/heat+1995=11",       # rating out of range
    "2026-13-22T03:39:40,1,GET /create_account",          # month 13
    "2026-10-22T03:39:40,abc,GET /data/m/heat+1995/1.mpg",  # non-numeric user
    "2026-10-22T03:39:40,1,recommendation request x, status abc, result: a, 1 ms",
])
def test_malformed_lines(line):
    assert classify(line).type == MALFORMED


@pytest.mark.parametrize("text,reason", [
    ("java.net.ConnectException: Connection refused", "refused"),
    ("java.net.SocketException: Connection reset", "reset"),
    ("java.net.http.HttpTimeoutException: request timed out", "timeout"),
    ("Timeout", "timeout"),
    ("Not Found", "other"),
    ("", "other"),
    (None, "other"),
])
def test_error_reason(text, reason):
    assert error_reason(text) == reason


def test_event_time_seconds():
    assert event_time_seconds("1970-01-01T00:01:00") == 60.0
    assert event_time_seconds("not a time") is None
    assert event_time_seconds(None) is None


def test_personalization_window_ratio_and_eviction():
    w = PersonalizationWindow(window_seconds=300)
    assert w.ratio() is None
    w.add(0, ("a", "b"))
    w.add(10, ("a", "b"))
    w.add(20, ("c",))
    w.add(30, ("a", "b"))
    assert w.ratio() == pytest.approx(2 / 4)
    # At t=315 the first two (t=0, t=10) fall out of the 300 s window.
    w.add(315, ("d",))
    assert len(w) == 3
    assert w.ratio() == pytest.approx(3 / 3)
    w.add(400, ("d",))  # evicts t=20 and t=30
    assert len(w) == 2 and w.ratio() == pytest.approx(1 / 2)


def test_personalization_window_ignores_missing_time():
    w = PersonalizationWindow()
    w.add(None, ("a",))
    assert w.ratio() is None


def test_recorder_updates_metrics():
    prom = pytest.importorskip("prometheus_client")
    from monitoring.kafka_exporter import exporter

    def value(name, labels=None):
        v = prom.REGISTRY.get_sample_value(name, labels or {})
        return 0.0 if v is None else v

    before_0 = value("team24_kafka_recommendation_requests_total", {"status": "0"})
    before_reset = value("team24_kafka_recommendation_errors_total", {"reason": "reset"})
    before_malformed = value("team24_kafka_events_total", {"type": "malformed"})
    before_lat = value("team24_kafka_recommendation_latency_ms_count")

    rec = exporter.Recorder(window_seconds=300)
    for line in (OK_LINE, RESET_LINE, "junk"):
        rec.record(classify(line))

    assert value("team24_kafka_recommendation_requests_total", {"status": "0"}) == before_0 + 1
    assert value("team24_kafka_recommendation_errors_total", {"reason": "reset"}) == before_reset + 1
    assert value("team24_kafka_events_total", {"type": "malformed"}) == before_malformed + 1
    assert value("team24_kafka_recommendation_latency_ms_count") == before_lat + 1
    assert value("team24_kafka_personalization_ratio") == 1.0
    # Newest event time wins even when an older line arrives later.
    assert value("team24_kafka_last_event_timestamp_seconds") == pytest.approx(
        event_time_seconds("2026-10-22T03:40:00.123456"))
    assert not math.isnan(value("team24_kafka_personalization_ratio"))


# --- Red-team R08: line cap and linear-time parsing ----------------------------

OLD_LENIENT_RE = re.compile(  # the pre-fix (quadratic) pattern, as a behavioural reference
    r"^([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+),([0-9]+),recommendation request (.+?), "
    r"status ([0-9]+), result: (.*?)(?:, ([0-9]+(?:\.[0-9]+)?)\s*ms)?\s*$",
    re.ASCII,
)


def redos_line(repeats):
    return ("2026-10-25T10:00:00,1,recommendation request s, status 200, result: "
            + "a, status 200, result: " * repeats + "x")


def test_oversize_line_is_malformed_before_any_regex():
    line = redos_line(45_000)  # ~1 MB; the quadratic regex would take minutes
    assert len(line) > MAX_LINE_BYTES
    t = time.perf_counter()
    obs = classify(line)
    elapsed = time.perf_counter() - t
    assert (obs.type, obs.reason) == (MALFORMED, OVERSIZE)
    assert elapsed < 0.05
    assert classify(line.encode()).reason == OVERSIZE


@pytest.mark.parametrize("repeats", [100, 300, 690])  # up to the 16 KB cap
def test_crafted_lines_under_the_cap_are_fast(repeats):
    line = redos_line(repeats)
    assert len(line) <= MAX_LINE_BYTES
    t = time.perf_counter()
    classify(line)
    assert time.perf_counter() - t < 0.02


def test_classify_time_is_flat_from_1kb_to_1mb():
    times = []
    for repeats in (40, 4_000, 45_000):
        line = redos_line(repeats)
        t = time.perf_counter()
        for _ in range(5):
            classify(line)
        times.append((time.perf_counter() - t) / 5)
    assert max(times) < 0.01, times


def test_lenient_parser_is_linear_on_huge_input():
    line = redos_line(45_000)  # bypasses classify's cap: the function itself must be linear
    t = time.perf_counter()
    lenient_recommendation(line)
    assert time.perf_counter() - t < 0.1


@pytest.mark.parametrize("line", [
    REFUSED_LINE, RESET_LINE, TIMEOUT_LINE, OK_LINE,
    "2026-10-22T03:39:42,1,recommendation request " + HOST
    + ", status 0, result: java.net.ConnectException: Connection refused",
    "2026-10-22T03:39:42,1,recommendation request " + HOST
    + ", status 200, result: heat+1995, ronin+1998, 87.5ms  ",
    "2026-10-22T03:39:42,1,recommendation request " + HOST + ", status 503, result: , 3 ms",
    "2026-10-22T03:39:42,1,recommendation request " + HOST + ", status 500, result: 12 ms",
    "2026-10-22T03:39:42,1,recommendation request x, status abc, result: a, 1 ms",
    "2026-10-22T03:39:42,1,recommendation request , status 200, result: a, 1 ms",
    "2026-10-22T03:39:42,1,GET /data/m/heat+1995/1.mpg",
])
def test_lenient_parser_matches_old_regex(line):
    m = OLD_LENIENT_RE.match(line.strip())
    assert lenient_recommendation(line) == (m.groups() if m else None)


def test_status_label_allow_list():
    for s in ("0", "200", "404", "429", "500", "502", "503", "504"):
        assert status_label(s) == s
    for s in ("201", "999", "0200", "12345678901234567890"):
        assert status_label(s) == "other"


# --- Red-team R04: the window is bounded ----------------------------------------

def test_window_is_bounded_by_size():
    w = PersonalizationWindow(window_seconds=10**9, max_items=100)
    for i in range(1000):
        w.add(i, (str(i),))
    assert len(w) == 100 and w.ratio() == 1.0


def test_window_ignores_items_already_outside():
    w = PersonalizationWindow(window_seconds=300)
    w.add(1000, ("a",))
    w.add(10, ("b",))  # a 1970-ish straggler must not sit at the head forever
    assert len(w) == 1


def test_window_advance_evicts_without_new_items():
    w = PersonalizationWindow(window_seconds=300)
    w.add(0, ("a",))
    w.advance(400)  # e.g. a watch event: 200s stopped, the window must empty
    assert len(w) == 0 and w.ratio() is None
