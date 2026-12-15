"""
Pure logic for the Kafka exporter: line -> Observation, error classification,
event-time conversion and the sliding personalization window.

No Kafka, no prometheus_client, no I/O, so all of it is unit-tested with
sample lines (tests/test_monitoring_kafka_exporter.py).

Lines are parsed with pipeline.parsing.parse_line (the same schema the
training pipeline enforces). Recommendation lines that it rejects (e.g. a
grader-side failure logged without a latency, or an unusual timestamp) get a
second, more lenient look here, because for availability a failed request
must never be counted as "malformed": it is exactly what we need to see.

Every line is length-checked first: anything over MAX_LINE_BYTES is dropped
as malformed (reason "oversize") before any regex runs. pipeline.parsing's
RECOMMEND_RE backtracks quadratically on crafted lines (92 KB took 2 s,
690 KB froze the consumer past max_poll_interval_ms); capped at 16 KB the
worst case is ~60 ms. The lenient fallback below uses string splitting and
is linear on any input.
"""

import re
from collections import Counter, deque
from datetime import datetime, timezone
from typing import NamedTuple, Optional, Tuple

from pipeline.parsing import (AccountEvent, RateEvent, RecommendationEvent,
                              WatchEvent, parse_line)

WATCH, RATE, RECOMMENDATION, CREATE_ACCOUNT, MALFORMED = (
    "watch", "rate", "recommendation", "create_account", "malformed")
EVENT_TYPES = (WATCH, RATE, RECOMMENDATION, CREATE_ACCOUNT, MALFORMED)

REFUSED, RESET, TIMEOUT, OTHER = "refused", "reset", "timeout", "other"
ERROR_REASONS = (REFUSED, RESET, TIMEOUT, OTHER)

# Real lines are < 1 KB (20 movie IDs). Anything longer is junk or an attack.
MAX_LINE_BYTES = 16 * 1024

# Why a line is malformed (team24_kafka_malformed_total{reason}).
OVERSIZE, UNPARSED = "oversize", "unparsed"
MALFORMED_REASONS = (OVERSIZE, UNPARSED)

# HTTP statuses we keep as their own label value; anything else is "other",
# so a flood of odd status digits cannot create unbounded series.
KNOWN_STATUSES = ("0", "200", "400", "404", "408", "429", "500", "502", "503", "504")
OTHER_STATUS = "other"

# Lenient fallback for recommendation lines only: any timestamp-ish prefix,
# any status digits, latency optional. Only the fixed-shape prefix is a regex
# (no nested or overlapping quantifiers); the rest is split with str.find so
# the cost is linear in the line length whatever the content.
_LENIENT_PREFIX_RE = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+),([0-9]+),recommendation request ", re.ASCII)
_STATUS_SEP, _RESULT_SEP = ", status ", ", result: "
_LATENCY_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms", re.ASCII)


def status_label(status):
    """Status string -> bounded Prometheus label value."""
    return status if status in KNOWN_STATUSES else OTHER_STATUS


def lenient_recommendation(line):
    r"""Recommendation line -> (ts, user, server, status, result, latency_or_None), or None.

    Equivalent to the old regex
    ``^TS,USER,recommendation request (.+?), status ([0-9]+), result: (.*?)(?:, LAT\s*ms)?\s*$``
    except that the first ", status " is taken as the separator.
    """
    line = line.strip()
    m = _LENIENT_PREFIX_RE.match(line)
    if not m:
        return None
    rest = line[m.end():]
    i = rest.find(_STATUS_SEP, 1)        # server is at least one character
    if i < 0:
        return None
    server, rest = rest[:i], rest[i + len(_STATUS_SEP):]
    j = rest.find(_RESULT_SEP)
    if j <= 0 or not rest[:j].isdigit() or not rest[:j].isascii():
        return None
    status, result = rest[:j], rest[j + len(_RESULT_SEP):]
    latency = None
    head, sep, tail = result.rpartition(", ")
    if sep and len(tail) < 64:
        lm = _LATENCY_RE.fullmatch(tail)
        if lm:
            latency, result = lm.group(1), head
    return m.group(1), m.group(2), server, status, result, latency


class Observation(NamedTuple):
    type: str                               # one of EVENT_TYPES
    event_time: Optional[float] = None      # unix seconds (UTC), None if unknown
    status: Optional[str] = None            # recommendation only, e.g. "200", "0"
    reason: Optional[str] = None            # non-200 recommendation, or why malformed
    latency_ms: Optional[float] = None      # recommendation only
    results: Optional[Tuple[str, ...]] = None  # status 200 only
    rating: Optional[int] = None            # rate only
    # Added for the continuous accuracy / cost / drift metrics (continuous.py).
    user_id: Optional[str] = None           # every non-malformed type
    movie_id: Optional[str] = None          # watch and rate
    minute: Optional[int] = None            # watch only: which one-minute segment


def event_time_seconds(ts):
    """ISO timestamp from the log (naive, UTC) -> unix seconds, or None.

    Python 3.11+ accepts the 9-digit nanosecond fractions the graders log.
    """
    try:
        dt = datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def error_reason(result_text):
    """Classify the 'result:' text of a non-200 request."""
    text = (result_text or "").lower()
    if "refused" in text:
        return REFUSED
    if "reset" in text:
        return RESET
    if "timeout" in text or "timed out" in text:
        return TIMEOUT
    return OTHER


def classify(line):
    """One raw Kafka value (bytes or str) -> Observation. Never raises."""
    try:
        if isinstance(line, (bytes, bytearray, str)) and len(line) > MAX_LINE_BYTES:
            return Observation(MALFORMED, reason=OVERSIZE)  # before any regex
        return _classify(line)
    except Exception:  # defensive: bad input must never kill the consumer
        return Observation(MALFORMED, reason=UNPARSED)


def _classify(line):
    if isinstance(line, (bytes, bytearray)):
        line = bytes(line).decode("utf-8", errors="replace")
    if not isinstance(line, str):
        return Observation(MALFORMED, reason=UNPARSED)
    if len(line.encode("utf-8", errors="replace")) > MAX_LINE_BYTES:
        return Observation(MALFORMED, reason=OVERSIZE)

    # A real line has one ", status ". Repeats are what drives RECOMMEND_RE's
    # backtracking, so such lines skip parse_line and get the linear parser.
    event = parse_line(line) if line.count(_STATUS_SEP) <= 1 else None
    if isinstance(event, WatchEvent):
        return Observation(WATCH, event_time_seconds(event.timestamp), user_id=event.user_id,
                           movie_id=event.movie_id, minute=event.minute)
    if isinstance(event, RateEvent):
        return Observation(RATE, event_time_seconds(event.timestamp), rating=event.rating,
                           user_id=event.user_id, movie_id=event.movie_id)
    if isinstance(event, AccountEvent):
        return Observation(CREATE_ACCOUNT, event_time_seconds(event.timestamp),
                           user_id=event.user_id)
    if isinstance(event, RecommendationEvent):
        status = str(event.status)
        if status == "200":
            return Observation(RECOMMENDATION, event_time_seconds(event.timestamp),
                               status=status, latency_ms=event.response_time_ms,
                               results=event.results, user_id=event.user_id)
        # parse_line drops the error text; re-read it for the reason.
        parts = lenient_recommendation(line)
        reason = error_reason(parts[4] if parts else line)
        return Observation(RECOMMENDATION, event_time_seconds(event.timestamp),
                           status=status, reason=reason,
                           latency_ms=event.response_time_ms, user_id=event.user_id)

    parts = lenient_recommendation(line)
    if parts:
        ts, user, _server, status, result, latency = parts
        latency = float(latency) if latency is not None else None
        if status == "200":
            results = tuple(r.strip() for r in result.split(",") if r.strip())
            return Observation(RECOMMENDATION, event_time_seconds(ts), status=status,
                               latency_ms=latency, results=results, user_id=user)
        return Observation(RECOMMENDATION, event_time_seconds(ts), status=status,
                           reason=error_reason(result), latency_ms=latency, user_id=user)

    return Observation(MALFORMED, reason=UNPARSED)


class PersonalizationWindow:
    """Distinct result lists / requests over a sliding event-time window.

    The window is anchored on the newest event time seen (not wall clock),
    so replaying or lagging the stream gives the same answer. ratio() is
    None while the window is empty.

    Bounded two ways, so one bad timestamp cannot pin it: items older than
    the window when they arrive are ignored, and at most max_items are kept
    (oldest dropped first). Callers drop future-dated events before add()
    (see Recorder), and call advance() with the event time of *every*
    message so the window also empties when status-200 requests stop.
    """

    def __init__(self, window_seconds=300.0, max_items=50_000):
        self.window_seconds = float(window_seconds)
        self.max_items = int(max_items)
        self._items = deque()        # (event_time, results), in arrival order
        self._counts = Counter()     # results -> occurrences in window
        self._newest = None

    def add(self, event_time, results):
        if event_time is None:
            return
        if self._newest is not None and event_time < self._newest - self.window_seconds:
            return  # already outside the window
        results = tuple(results or ())
        self._items.append((event_time, results))
        self._counts[results] += 1
        self.advance(event_time)
        while len(self._items) > self.max_items:
            self._pop()

    def advance(self, event_time):
        """Move the window's right edge to event_time (if newer) and evict."""
        if event_time is None:
            return
        if self._newest is None or event_time > self._newest:
            self._newest = event_time
        self._evict()

    def _pop(self):
        _, results = self._items.popleft()
        self._counts[results] -= 1
        if self._counts[results] <= 0:
            del self._counts[results]

    def _evict(self):
        if self._newest is None:
            return
        cutoff = self._newest - self.window_seconds
        while self._items and self._items[0][0] < cutoff:
            self._pop()

    def __len__(self):
        return len(self._items)

    def ratio(self):
        if not self._items:
            return None
        return len(self._counts) / len(self._items)
