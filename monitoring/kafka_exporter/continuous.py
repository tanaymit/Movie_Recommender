"""
Continuous (streaming) versions of the three offline M2 measurements, so that
accuracy, cost and drift are monitored while the service runs instead of
being a number in a report:

  * OnlineAccuracy  W6 (pipeline/online.py)   request-level Hit@20 on watches
  * CostTracker     W7 (pipeline/cost.py)     licence cost per play, attributed share
  * DriftMonitor    W5 (pipeline/quality.py)  total variation + permutation null

Pure logic: no Kafka, no prometheus_client. exporter.py's Recorder feeds it
Observations and publishes the numbers. Everything is bounded:

  * OnlineAccuracy keeps at most one pending request per user (a newer
    request supersedes the older one, exactly as in W6), capped at
    max_pending users; the oldest are evicted and counted, never scored.
    Outcomes are kept as <= window/60 one-minute buckets.
  * CostTracker keeps one (time, list) per user for attribution (cap
    max_users, lists stored as arrays of 32-bit hashes, ~100 bytes each) and a
    short-lived duplicate filter (cap dedup_max).
  * DriftMonitor keeps one counter per feature value per minute for the
    current window, and one frozen reference.

Event time, not wall clock, drives every window, and callers drop
future-dated events before calling in (Recorder does, see MAX_FUTURE_SECONDS).
"""

import heapq
import json
import logging
import math
import os
import tempfile
import time
import zlib
from array import array
from collections import Counter, OrderedDict, deque

from pipeline.cost import _valid_cost
from pipeline.quality import _drift_row
from pipeline.validation import recommendation_errors, valid_user_id

log = logging.getLogger("team24.continuous")

# --- Definitions shared with the offline pipeline -------------------------
# W6 default: a request is a hit when the user starts a recommended movie
# (watch event for minute 1, the play-start proxy) within 60 minutes and before
# their next request. python -m pipeline online uses the same numbers.
HORIZON_SECONDS = 60 * 60
START_MINUTE = 1
MAX_VALID_LATENCY_MS = 600          # pipeline.online: slower requests are failures
# W7: a play is attributed when the movie was in the user's most recent list
# served within 24 h before the play.
ATTRIBUTION_WINDOW_SECONDS = 24 * 3600


def movie_key(movie_id):
    """32-bit hash of a movie id: lists are stored as arrays of these (a
    20-id list is ~100 bytes instead of ~1.5 KB of strings). A collision
    attributes a play to the wrong movie with probability ~20 / 4e9."""
    return zlib.crc32(movie_id.encode("utf-8", "replace"))


def _keys(results):
    return array("I", [movie_key(m) for m in results])


# --- Movie table -----------------------------------------------------------

class MovieTable:
    """movie id -> licence cost (USD per play) and genres, from the cached
    Movie API data (movies.jsonl). Reloaded when the file changes; a missing
    file gives an empty table (every play is then 'unpriced', never $0)."""

    def __init__(self, path=None, reload_seconds=300.0, clock=time.time):
        self.path, self.reload_seconds, self.clock = path, float(reload_seconds), clock
        self.costs, self.genres = {}, {}
        self.invalid_cost = self.missing_cost = 0
        self.loaded_at = None
        self._stamp = None
        self._checked = None
        self.reload(force=True)

    def maybe_reload(self):
        now = self.clock()
        if self._checked is None or now - self._checked >= self.reload_seconds:
            self.reload()

    def reload(self, force=False):
        self._checked = self.clock()
        if not self.path:
            return False
        try:
            st = os.stat(self.path)
        except OSError:
            if force:
                log.warning("movie table %s not readable: plays will be unpriced", self.path)
            return False
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp == self._stamp:
            return False
        costs, genres, invalid, missing = {}, {}, 0, 0
        try:
            with open(self.path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        movie = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(movie, dict) or not movie.get("id"):
                        continue
                    movie_id = str(movie["id"])
                    names = tuple(g["name"] for g in movie.get("genres") or ()
                                  if isinstance(g, dict) and isinstance(g.get("name"), str))
                    genres[movie_id] = names
                    # pipeline.cost reads license_cost; the spec calls it cost.
                    raw = movie.get("license_cost", movie.get("cost"))
                    if raw is None:
                        missing += 1
                        continue
                    value = _valid_cost(raw)
                    if value is None:
                        invalid += 1
                        continue
                    costs[movie_id] = value
        except OSError as exc:
            log.warning("cannot read movie table %s: %s", self.path, exc)
            return False
        self.costs, self.genres = costs, genres
        self.invalid_cost, self.missing_cost = invalid, missing
        self.loaded_at, self._stamp = self.clock(), stamp
        log.info("movie table: %d priced movies, %d without cost, %d invalid",
                 len(costs), missing, invalid)
        return True

    def cost(self, movie_id):
        return self.costs.get(movie_id)

    def genres_of(self, movie_id):
        return self.genres.get(movie_id) or ("<unknown>",)


# --- Online accuracy (W6, streaming) ----------------------------------------

class _Pending:
    __slots__ = ("ts", "valid", "keys", "hit", "tied", "sig")

    def __init__(self, ts, valid, keys, sig):
        self.ts, self.valid, self.keys, self.sig = ts, valid, keys, sig
        self.hit = self.tied = False


class OnlineAccuracy:
    """Request-level Hit@20, one request at a time.

    Same attribution as pipeline.online.evaluate: the latest request of a
    user is credited with a strictly later minute-1 watch of a listed movie if
    it is within the horizon and before the user's next request (any status,
    so a failed request still supersedes); a request is eligible only if it
    was a valid 200 (<= 600 ms, well-formed list) and not ambiguous (two
    different requests at the same instant).

    A request is *final* when the user sends the next one (the window is then
    closed for certain) or when event time passes ts + horizon. Final requests
    are counted once in a one-minute bucket; the rolling rate sums the
    buckets of the last `window` seconds. A request evicted before it is
    final (max_pending exceeded) is dropped uncounted: its outcome is unknown.
    """

    def __init__(self, horizon=HORIZON_SECONDS, start_minute=START_MINUTE, window=3600.0,
                 max_pending=200_000, min_eligible=200):
        self.horizon, self.start_minute = float(horizon), int(start_minute)
        self.window, self.max_pending = float(window), int(max_pending)
        self.min_eligible = int(min_eligible)
        self.pending = {}
        self._heap = []                 # (request ts, user), lazily invalidated
        self.newest = None
        self._buckets = deque()         # [minute index, eligible, hits]
        self.eligible_total = self.hits_total = 0
        self.evicted_total = self.late_total = 0

    # ---- inputs
    def on_request(self, user, ts, status, results, latency_ms):
        valid = (status == "200" and bool(results) and not recommendation_errors(results)
                 and latency_ms is not None and math.isfinite(latency_ms)
                 and latency_ms <= MAX_VALID_LATENCY_MS)
        sig = (valid, tuple(results or ()))
        cur = self.pending.get(user)
        if cur is not None:
            if ts < cur.ts:
                self.late_total += 1    # arrived after a newer request: order unknown
                return
            if ts == cur.ts:
                if sig != cur.sig:
                    cur.tied = True     # two different requests at one instant
                return
            self._finalize(cur)
        self.pending[user] = _Pending(ts, valid, _keys(results or ()) if valid else (), sig)
        heapq.heappush(self._heap, (ts, user))
        self.advance(ts)
        self._cap()

    def on_watch(self, user, ts, movie_id, minute):
        self.advance(ts)
        if minute != self.start_minute:
            return
        cur = self.pending.get(user)
        if (cur is not None and cur.valid and not cur.hit
                and cur.ts < ts <= cur.ts + self.horizon
                and movie_key(movie_id) in cur.keys):
            cur.hit = True

    def advance(self, ts):
        """Event time reached ts: mature requests older than the horizon."""
        if self.newest is None or ts > self.newest:
            self.newest = ts
        while self._heap and self._heap[0][0] + self.horizon <= self.newest:
            rts, user = heapq.heappop(self._heap)
            cur = self.pending.get(user)
            if cur is not None and cur.ts == rts:
                del self.pending[user]
                self._finalize(cur)
        if len(self._heap) > 4 * self.max_pending + 1000:   # lazily dead entries
            self._heap = [(c.ts, u) for u, c in self.pending.items()]
            heapq.heapify(self._heap)
        self._expire()

    # ---- bookkeeping
    def _finalize(self, req):
        if not req.valid or req.tied:
            return
        self.eligible_total += 1
        self.hits_total += req.hit
        idx = int(self.newest // 60)
        if self._buckets and self._buckets[-1][0] == idx:
            b = self._buckets[-1]
        else:
            b = [idx, 0, 0]
            self._buckets.append(b)
        b[1] += 1
        b[2] += req.hit

    def _expire(self):
        floor = int(self.newest // 60) - int(self.window // 60)
        while self._buckets and self._buckets[0][0] <= floor:
            self._buckets.popleft()

    def _cap(self):
        while len(self.pending) > self.max_pending and self._heap:
            rts, user = heapq.heappop(self._heap)
            cur = self.pending.get(user)
            if cur is not None and cur.ts == rts:
                del self.pending[user]
                self.evicted_total += 1

    # ---- output
    def window_counts(self):
        return (sum(b[1] for b in self._buckets), sum(b[2] for b in self._buckets))

    def rate(self):
        """(hit rate or None when fewer than min_eligible outcomes, eligible, hits)."""
        eligible, hits = self.window_counts()
        return (hits / eligible if eligible >= self.min_eligible else None), eligible, hits


# --- Cost (W7, streaming) ---------------------------------------------------

class CostTracker:
    """Licence cost per play.

    A play is a watch event for the play-start minute (default 1, as in W6)
    of a (user, movie) pair, counted once while a duplicate filter remembers
    it (dedup_ttl of event time, so retries and repeated lines do not charge
    twice and a re-watch hours later is a new play). pipeline.cost counts the
    first segment it sees of each pair, which on a snapshot also charges films
    that were already running when the snapshot began (66k of 82k "plays" in
    the 2026-10-25 snapshot); a live exporter sees the real starts.

    A play is attributed when the movie was in the user's last status-200
    list served within the attribution window before the play (W7 rule).
    """

    def __init__(self, movies, start_minute=START_MINUTE,
                 attribution_window=ATTRIBUTION_WINDOW_SECONDS, max_users=300_000,
                 dedup_ttl=2 * 3600.0, dedup_max=500_000):
        self.movies, self.start_minute = movies, int(start_minute)
        self.attribution_window = float(attribution_window)
        self.max_users, self.dedup_ttl, self.dedup_max = int(max_users), float(dedup_ttl), int(dedup_max)
        self._lists = OrderedDict()      # user -> (ts, array of movie keys), LRU
        self._seen = OrderedDict()       # hash((user, movie)) -> ts
        self.plays_priced = self.plays_unpriced = 0
        self.attributed_plays = 0
        self.cost_usd = self.attributed_cost_usd = 0.0

    def on_list(self, user, ts, results):
        old = self._lists.get(user)
        if old is not None and ts < old[0]:
            return
        self._lists[user] = (ts, _keys(results))
        self._lists.move_to_end(user)
        while len(self._lists) > self.max_users:
            self._lists.popitem(last=False)

    def on_watch(self, user, ts, movie_id, minute):
        """Returns (cost or None, attributed) for a new play, else None."""
        if minute != self.start_minute:
            return None
        key = hash((user, movie_id))
        last = self._seen.get(key)
        if last is not None and ts - last < self.dedup_ttl:
            return None
        self._seen[key] = ts
        self._seen.move_to_end(key)
        while self._seen and (len(self._seen) > self.dedup_max
                              or next(iter(self._seen.values())) < ts - self.dedup_ttl):
            self._seen.popitem(last=False)
        cost = self.movies.cost(movie_id)
        served = self._lists.get(user)
        attributed = bool(served and 0 <= ts - served[0] <= self.attribution_window
                          and movie_key(movie_id) in served[1])
        if cost is None:
            self.plays_unpriced += 1
        else:
            self.plays_priced += 1
            self.cost_usd += cost
        if attributed:
            self.attributed_plays += 1
            self.attributed_cost_usd += cost or 0.0
        return cost, attributed


# --- Drift (W5, streaming) --------------------------------------------------

DRIFT_SOURCE = "kafka"
DRIFT_FEATURES = ("event_type", "rating", "request_user_bucket", "watched_genre",
                  "watched_top_movies")
TOP_MOVIES = 100                     # popularity concentration: share of plays in the
                                     # reference's top-100 movies
STATE_VERSION = 1


class DriftMonitor:
    """Current vs reference distribution of key Kafka features.

    Features (names follow pipeline.quality where one exists):
      event_type            mix of watch / rate / recommendation / create_account
      rating                1..10 star distribution
      request_user_bucket   user id // 100000 of recommendation requests
      watched_genre         genres of started plays (movies.jsonl)
      watched_top_movies    started plays in the reference's top-100 movies vs others
                            (popularity concentration)

    Reference. The first `baseline_seconds` of event time (default 6 h) are
    accumulated and then FROZEN to `state_path` (JSON, atomic replace); a
    restart reloads the frozen file, or resumes a half-built one from its
    last checkpoint, so a restart never resets the reference. To re-baseline,
    delete the file (monitoring/README.md).

    Scoring is W5's: total variation distance, flagged when it is >= threshold
    AND above the 99th percentile of the distance two same-size samples of
    one distribution would show (permutation null, pipeline.quality), plus
    NULL_MARGIN; fewer than min_samples on either side is "insufficient data".
    """

    def __init__(self, movies, state_path=None, baseline_seconds=6 * 3600.0,
                 window_seconds=3600.0, threshold=0.2, min_samples=100,
                 checkpoint_seconds=600.0, clock=time.time):
        self.movies, self.state_path = movies, state_path
        self.baseline_seconds, self.window_seconds = float(baseline_seconds), float(window_seconds)
        self.threshold, self.min_samples = float(threshold), int(min_samples)
        self.checkpoint_seconds, self.clock = float(checkpoint_seconds), clock
        self.frozen = False
        self.persisted = False
        self.first_ts = self.last_ts = None
        self.reference = {f: Counter() for f in DRIFT_FEATURES}
        self.movie_plays = Counter()     # while building, to pick the top movies
        self.top_movies = frozenset()
        self._buckets = {}               # minute index -> {feature: Counter}
        self._newest_idx = -1
        self._saved_at = None
        self._load()

    # ---- persistence
    def _load(self):
        if not self.state_path or not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path) as f:
                state = json.load(f)
            if state.get("version") != STATE_VERSION:
                raise ValueError("unknown state version")
            self.reference = {f: Counter({k: int(v) for k, v in
                                          state["features"].get(f, {}).items()})
                              for f in DRIFT_FEATURES}
            self.first_ts, self.last_ts = state["first_ts"], state["last_ts"]
            self.frozen = bool(state["frozen"])
            self.top_movies = frozenset(state.get("top_movies") or ())
            self.movie_plays = Counter({k: int(v) for k, v in
                                        (state.get("movie_plays") or {}).items()})
            self.persisted = True
            log.info("drift reference loaded from %s (%s, %d events)", self.state_path,
                     "frozen" if self.frozen else "still building",
                     sum(self.reference["event_type"].values()))
        except Exception as exc:        # corrupt file: start a new baseline, loudly
            log.error("cannot use drift reference %s (%s: %s); building a new one",
                      self.state_path, type(exc).__name__, exc)
            self.reference = {f: Counter() for f in DRIFT_FEATURES}
            self.first_ts = self.last_ts = None
            self.frozen, self.top_movies, self.movie_plays = False, frozenset(), Counter()

    def save(self):
        if not self.state_path:
            return False
        state = {"version": STATE_VERSION, "frozen": self.frozen, "source": DRIFT_SOURCE,
                 "first_ts": self.first_ts, "last_ts": self.last_ts,
                 "baseline_seconds": self.baseline_seconds,
                 "features": {f: dict(c) for f, c in self.reference.items()},
                 "top_movies": sorted(self.top_movies),
                 "movie_plays": {} if self.frozen else dict(self.movie_plays)}
        try:
            d = os.path.dirname(os.path.abspath(self.state_path))
            fd, tmp = tempfile.mkstemp(dir=d, prefix=".drift-", suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_path)
            self.persisted = True
        except OSError as exc:
            self.persisted = False
            log.warning("cannot write drift reference %s: %s", self.state_path, exc)
        self._saved_at = self.clock()
        return self.persisted

    # ---- inputs
    def _features(self, obs):
        out = [("event_type", obs.type)]
        if obs.rating is not None:
            out.append(("rating", str(obs.rating)))
        if obs.type == "recommendation" and obs.user_id and obs.user_id.isdigit():
            out.append(("request_user_bucket", str(int(obs.user_id) // 100000)))
        if obs.type == "watch" and obs.minute == START_MINUTE and obs.movie_id:
            for genre in self.movies.genres_of(obs.movie_id):
                out.append(("watched_genre", genre))
        return out

    def add(self, obs, ts):
        if self.frozen:
            self._add_current(obs, ts)
            return
        for feature, value in self._features(obs):
            self.reference[feature][value] += 1
        if obs.type == "watch" and obs.minute == START_MINUTE and obs.movie_id:
            self.movie_plays[obs.movie_id] += 1
        if self.first_ts is None or ts < self.first_ts:
            self.first_ts = ts
        if self.last_ts is None or ts > self.last_ts:
            self.last_ts = ts
        if self.last_ts - self.first_ts >= self.baseline_seconds:
            self._freeze()
        elif (self.state_path and (self._saved_at is None
                                   or self.clock() - self._saved_at >= self.checkpoint_seconds)):
            self.save()

    def _freeze(self):
        self.top_movies = frozenset(m for m, _ in self.movie_plays.most_common(TOP_MOVIES))
        total = sum(self.movie_plays.values())
        top = sum(self.movie_plays[m] for m in self.top_movies)
        self.reference["watched_top_movies"] = Counter(
            {"top": top, "other": total - top} if total else {})
        self.movie_plays = Counter()
        self.frozen = True
        self.save()
        log.info("drift reference FROZEN: %d events over %.1f h",
                 sum(self.reference["event_type"].values()),
                 (self.last_ts - self.first_ts) / 3600)

    def _add_current(self, obs, ts):
        idx = int(ts // 60)
        newest = self._newest_idx = max(self._newest_idx, idx)
        if idx <= newest - int(self.window_seconds // 60):
            return                      # older than the whole window
        bucket = self._buckets.get(idx)
        if bucket is None:
            bucket = self._buckets[idx] = {f: Counter() for f in DRIFT_FEATURES}
        for feature, value in self._features(obs):
            bucket[feature][value] += 1
        if obs.type == "watch" and obs.minute == START_MINUTE and obs.movie_id:
            bucket["watched_top_movies"]["top" if obs.movie_id in self.top_movies else "other"] += 1
        floor = newest - int(self.window_seconds // 60)
        for old in [i for i in self._buckets if i <= floor]:
            del self._buckets[old]

    # ---- output
    def progress(self):
        """Fraction of the baseline collected (1.0 once frozen)."""
        if self.frozen:
            return 1.0
        if self.first_ts is None:
            return 0.0
        return min(1.0, (self.last_ts - self.first_ts) / self.baseline_seconds)

    def current(self):
        cur = {f: Counter() for f in DRIFT_FEATURES}
        for counts in self._buckets.values():
            for f, c in counts.items():
                cur[f].update(c)
        return cur

    def evaluate(self):
        """{feature: row} with total_variation, noise_p99, status
        ("ok" | "drift" | "insufficient_data"); {} until the reference is frozen."""
        if not self.frozen:
            return {}
        cur = self.current()
        rows = {}
        for feature in DRIFT_FEATURES:
            row = _drift_row(feature, dict(self.reference[feature]), dict(cur[feature]),
                             self.threshold, self.min_samples)
            row["current_n"] = sum(cur[feature].values())
            rows[feature] = row
        return rows


class Continuous:
    """The three trackers behind one observe() call (what Recorder uses)."""

    def __init__(self, movies=None, accuracy=None, cost=None, drift=None):
        self.movies = movies if movies is not None else MovieTable(None)
        self.accuracy = accuracy if accuracy is not None else OnlineAccuracy()
        self.cost = cost if cost is not None else CostTracker(self.movies)
        self.drift = drift if drift is not None else DriftMonitor(self.movies)

    def observe(self, obs, ts):
        """Feed one non-malformed Observation with a plausible event time."""
        user = obs.user_id
        if user is None or not valid_user_id(user):
            return
        if obs.type == "recommendation":
            self.accuracy.on_request(user, ts, obs.status, obs.results, obs.latency_ms)
            if obs.status == "200" and obs.results:
                self.cost.on_list(user, ts, obs.results)
        elif obs.type == "watch" and obs.movie_id is not None:
            self.accuracy.on_watch(user, ts, obs.movie_id, obs.minute)
            self.cost.on_watch(user, ts, obs.movie_id, obs.minute)
        else:
            self.accuracy.advance(ts)
        self.drift.add(obs, ts)
