"""
Pure parsers for movielog Kafka lines. No I/O, so every event type and every
kind of malformed line can be unit-tested without a broker.

Line formats (project.md):
    <time>,<userid>,GET /data/m/<movieid>/<minute>.mpg
    <time>,<userid>,GET /rate/<movieid>=<rating>
    <time>,<userid>,GET /create_account
    <time>,<userid>,recommendation request <server>, status <code>, result: <recs>, <responsetime>

parse_line() returns one of the event tuples below, or None for anything it
does not recognise or that breaks the schema (timestamp that is not a real
date/time, non-numeric user, rating outside 1-10). Callers count the Nones;
they never raise.

All patterns are ASCII-only: Python's \\d also matches e.g. fullwidth digits,
which int() accepts but pandas cannot parse as a timestamp.
"""

import re
from pipeline.validation import valid_user_id, valid_movie_id
from datetime import datetime
from typing import NamedTuple, Optional, Tuple, Union

_TS = r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?)"
_USER = r"([0-9]+)"
# Movie IDs are slugs like "the+shining+1980": no slash, comma or whitespace.
_MOVIE = r"([^/,\s]+?)"

WATCH_RE = re.compile(rf"^{_TS},{_USER},GET /data/m/{_MOVIE}/([0-9]+)\.mpg$", re.ASCII)
RATE_RE = re.compile(rf"^{_TS},{_USER},GET /rate/{_MOVIE}=([0-9]+)$", re.ASCII)
ACCOUNT_RE = re.compile(rf"^{_TS},{_USER},GET /create_account$", re.ASCII)
# The recommendation line is matched in two linear steps (prefix regex, then a
# split on the last ", " for the latency). A single regex with
# "result: (.*), <latency>$" backtracks quadratically on hostile lines: a 92 KB
# line took ~1.9 s.
RECOMMEND_PREFIX_RE = re.compile(
    rf"^{_TS},{_USER},recommendation request (.+?), status ([0-9]+), result: ", re.ASCII
)
_LATENCY_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:ms)?", re.ASCII)

# Longest legitimate line is a recommendation with 20 ids (< 2 KB). Longer
# lines are rejected up front so no caller (snapshot readers, cost, online,
# quality) can be stalled by one hostile line. pipeline.ingest and the Kafka
# exporter keep their own caps as defence in depth.
MAX_LINE_CHARS = 16 * 1024

MIN_RATING, MAX_RATING = 1, 10


class WatchEvent(NamedTuple):
    timestamp: str
    user_id: str
    movie_id: str
    minute: int


class RateEvent(NamedTuple):
    timestamp: str
    user_id: str
    movie_id: str
    rating: int


class AccountEvent(NamedTuple):
    timestamp: str
    user_id: str


class RecommendationEvent(NamedTuple):
    timestamp: str
    user_id: str
    server: str
    status: int
    results: Tuple[str, ...]    # empty when status != 200 (result is an error text)
    response_time_ms: float


Event = Union[WatchEvent, RateEvent, AccountEvent, RecommendationEvent]


def valid_timestamp(ts):
    """True if ts is a real calendar date/time (rejects month 13, hour 99, ...).

    Hour 24 is checked explicitly: Python 3.13 added support for the ISO 8601
    end-of-day form, so fromisoformat("...T24:00:00") no longer raises, it
    rolls to midnight the next day. The stream never means that, and silently
    shifting an event to another date is worse than dropping it, so reject it
    on every version rather than depend on the interpreter's.
    """
    try:
        parsed = datetime.fromisoformat(ts)
    except ValueError:
        return False
    # A rolled-over hour 24 reaches here as 00:00 on the following day.
    if parsed.hour == 0 and "T24:" in ts:
        return False
    return True


# Count of lines whose conversion raised (e.g. a 5000-digit rating, which
# int() refuses past sys.get_int_max_str_digits). A one-element list so
# callers can read and reset it without importing a module-level global.
PARSE_ERRORS = [0]
# Count of lines rejected for exceeding MAX_LINE_CHARS (they also return None).
OVERSIZE_LINES = [0]


def parse_line(line) -> Optional[Event]:
    """Parse one Kafka log line into an event, or None if it is malformed."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    if not isinstance(line, str):
        return None
    if len(line) > MAX_LINE_CHARS:
        OVERSIZE_LINES[0] += 1
        return None
    line = line.strip()
    if not line:
        return None

    try:
        event = _match(line)
    except (ValueError, OverflowError):
        # parse_line never raises at its callers (a poison line must not kill
        # an ingest). The failure is still recorded, because ingest reports it
        # separately from an ordinary non-matching line: a spike in conversion
        # errors means the stream changed shape, not just that it has noise.
        PARSE_ERRORS[0] += 1
        return None
    if event is None or not valid_timestamp(event.timestamp) or not valid_user_id(event.user_id):
        return None
    if isinstance(event, (WatchEvent, RateEvent)) and not valid_movie_id(event.movie_id):
        return None
    return event


def _match(line):
    # Watches are >95% of the stream, so try them first.
    m = WATCH_RE.match(line)
    if m:
        ts, uid, mid, minute = m.groups()
        return WatchEvent(ts, uid, mid, int(minute))

    m = RATE_RE.match(line)
    if m:
        ts, uid, mid, rating = m.groups()
        rating = int(rating)
        if not MIN_RATING <= rating <= MAX_RATING:
            return None
        return RateEvent(ts, uid, mid, rating)

    m = RECOMMEND_PREFIX_RE.match(line)
    if m:
        ts, uid, server, status = m.groups()
        result, sep, tail = line[m.end():].rpartition(", ")
        latency = _LATENCY_RE.fullmatch(tail)
        if not sep or "\n" in result or not latency:
            return None
        latency = latency.group(1)
        status = int(status)
        results = tuple(r.strip() for r in result.split(",") if r.strip()) if status == 200 else ()
        return RecommendationEvent(ts, uid, server.strip(), status, results, float(latency))

    m = ACCOUNT_RE.match(line)
    if m:
        return AccountEvent(*m.groups())

    return None
