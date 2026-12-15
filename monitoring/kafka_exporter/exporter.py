"""
Kafka exporter: consumes movielog24 and exposes the grader-side view of our
service as Prometheus metrics (availability, latency, personalization,
event mix, ratings).

    python -m monitoring.kafka_exporter.exporter                # run
    python -m monitoring.kafka_exporter.exporter --healthcheck  # Docker healthcheck

Environment:
    KAFKA_BOOTSTRAP     broker through the SSH tunnel   (default localhost:9092)
    KAFKA_TOPIC         topic                            (default movielog24)
    KAFKA_GROUP_ID      consumer group                   (default team24-monitor)
    EXPORTER_ADDR       listen address                   (default 127.0.0.1)
    EXPORTER_PORT       listen port                      (default 9108)
    PERSONALIZATION_WINDOW_SECONDS                       (default 300)
    MAX_FUTURE_SECONDS  event times further ahead of the wall clock are
                        ignored and counted                (default 600)
    POISON_RETRIES      decode attempts before an undecodable record batch
                        is skipped and counted              (default 5)
    EXPORTER_EXIT_AFTER_SECONDS  exit 3 after this long without any broker
                        round trip, so `restart: unless-stopped` recreates
                        the container (0 = never)           (default 300)
    HEALTH_MAX_STALL_SECONDS  --healthcheck fails after this long without
                        progress                            (default 300)
    MOVIES_PATH         movies.jsonl (licence cost, genres)  (default /data/movies.jsonl)
    DRIFT_STATE_PATH    frozen drift reference (JSON)        (default /state/drift_reference.json)
    DRIFT_BASELINE_SECONDS  event time collected before the reference is
                        frozen                               (default 21600 = 6 h)
    DRIFT_WINDOW_SECONDS    current window compared to it    (default 3600)
    DRIFT_THRESHOLD     total-variation threshold (W5)       (default 0.2)
    ACCURACY_MAX_PENDING    users with an open request       (default 200000)
    ACCURACY_MIN_ELIGIBLE   matured requests needed before a rate is exported
                        (default 200)
    PLAY_START_MINUTE   watch minute that counts as a play start (default 1, as W6)

Offsets. A brand-new group starts at the latest offset, so the first start
does not replay history; afterwards committed offsets carry it across
restarts. A partition added to the topic later starts at its *earliest*
offset (it is new, so that is only its own few seconds of data), and
metadata is refreshed every 30 s, so new partitions are picked up within
~30 s and lose nothing. Counters restart at 0 with the process, which
Prometheus' rate()/increase() handle.

Failure handling (each one is a red-team finding; see monitoring/README.md):
  * Huge or crafted lines are dropped before any regex (parsing.py).
  * A record batch that cannot be decoded (missing codec library, corrupt
    bytes) is retried POISON_RETRIES times, then skipped and counted in
    team24_kafka_poison_batches_total / team24_kafka_skipped_messages_total.
    Without this kafka-python either raises on every poll forever or, in
    2.2.x, silently drops the whole fetch including good records.
  * Lag is computed by a separate client from end offsets minus the
    committed offset / consumed position, so a wedged consumer shows real
    lag instead of a frozen value.
  * `connected` is 1 only while polls succeed and the broker answered in
    the last 60 s.
  * If the shared network namespace is gone (the tunnel container restarted:
    only `lo` is left) or the broker has been unreachable for
    EXPORTER_EXIT_AFTER_SECONDS, the process exits 3; Docker restarts it into
    the tunnel's *current* namespace.
"""

import functools
import logging
import os
import signal
import socket
import sys
import threading
import time
import urllib.request

from prometheus_client import Counter, Gauge, Histogram, start_http_server

from monitoring.kafka_exporter.continuous import (DRIFT_SOURCE, HORIZON_SECONDS, Continuous, CostTracker,
                                                  DriftMonitor, MovieTable, OnlineAccuracy)
from monitoring.kafka_exporter.parsing import (ERROR_REASONS, EVENT_TYPES, KNOWN_STATUSES,
                                               MALFORMED, MALFORMED_REASONS, OTHER_STATUS,
                                               RATE, RECOMMENDATION, UNPARSED,
                                               PersonalizationWindow, classify, status_label)

log = logging.getLogger("team24.kafka_exporter")

LATENCY_BUCKETS_MS = (10, 25, 50, 100, 200, 300, 400, 500, 600, 800, 1000, 2000)
MAX_POLL_RECORDS = 500          # worst case 500 x ~60 ms (capped lines) << max_poll_interval
CONNECTED_MAX_AGE = 60.0        # seconds without a broker answer before connected = 0
EXIT_CODE_NO_NETWORK = 3

REQUESTS = Counter("team24_kafka_recommendation_requests",
                   "Recommendation requests seen in Kafka, by HTTP status "
                   "(0 = no response; unknown codes are 'other')",
                   ["status"])
ERRORS = Counter("team24_kafka_recommendation_errors",
                 "Non-200 recommendation requests seen in Kafka, by reason", ["reason"])
LATENCY = Histogram("team24_kafka_recommendation_latency_ms",
                    "Grader-observed latency of status-200 recommendations (ms)",
                    buckets=LATENCY_BUCKETS_MS)
PERSONALIZATION = Gauge("team24_kafka_personalization_ratio",
                        "Distinct result lists / status-200 requests over a sliding window "
                        "(NaN = no status-200 request in the window)")
WINDOW_ITEMS = Gauge("team24_kafka_personalization_window_items",
                     "Status-200 requests currently in the personalization window")
EVENTS = Counter("team24_kafka_events", "Kafka messages by event type", ["type"])
MALFORMED_LINES = Counter("team24_kafka_malformed",
                          "Malformed Kafka messages by reason (oversize = longer than "
                          "MAX_LINE_BYTES, dropped before parsing)", ["reason"])
FUTURE_EVENTS = Counter("team24_kafka_future_events",
                        "Messages whose event time is more than MAX_FUTURE_SECONDS ahead of "
                        "the wall clock; counted but their time is ignored")
RATINGS = Counter("team24_kafka_rating", "Ratings seen in Kafka, by star value", ["rating"])
LAST_EVENT = Gauge("team24_kafka_last_event_timestamp_seconds",
                   "Event time of the newest plausible message consumed (unix seconds)")
LAG = Gauge("team24_kafka_consumer_lag_messages",
            "Messages between the consumer position and the end of the topic "
            "(NaN = unknown, broker unreachable)")
CONNECTED = Gauge("team24_kafka_exporter_connected",
                  "1 while polls succeed and the broker answered in the last 60 s")
LAST_PROGRESS = Gauge("team24_kafka_exporter_last_progress_timestamp_seconds",
                      "Last time the consumer delivered records or was caught up "
                      "(process start until then)")
LAST_BROKER = Gauge("team24_kafka_exporter_last_broker_contact_timestamp_seconds",
                    "Last successful broker round trip (process start until then)")
POLL_ERRORS = Counter("team24_kafka_poll_errors", "Exceptions raised by consumer.poll()",
                      ["error"])
DECODE_ERRORS = Counter("team24_kafka_batch_decode_errors",
                        "Failed attempts to decode a record batch, by partition", ["partition"])
POISON_BATCHES = Counter("team24_kafka_poison_batches",
                         "Undecodable record batches skipped after POISON_RETRIES attempts",
                         ["partition"])
SKIPPED = Counter("team24_kafka_skipped_messages",
                  "Messages skipped because their batch could not be decoded", ["partition"])

# --- Continuous accuracy / cost / drift (continuous.py) ---------------------
ACCURACY_METRIC = "hit_rate_%dm" % (HORIZON_SECONDS // 60)
ONLINE_ACCURACY = Gauge("team24_online_accuracy",
                        "W6 request-level Hit@20 over the last hour of matured requests "
                        "(absent while fewer than ACCURACY_MIN_ELIGIBLE are matured)", ["metric"])
ACC_ELIGIBLE = Counter("team24_online_accuracy_eligible_requests",
                       "Matured status-200 requests scored for online accuracy")
ACC_HITS = Counter("team24_online_accuracy_hit_requests",
                   "Scored requests whose user started a recommended movie within 60 min")
ACC_EVICTED = Counter("team24_online_accuracy_evicted_requests",
                      "Open requests dropped unscored because max_pending was exceeded")
ACC_LATE = Counter("team24_online_accuracy_out_of_order_requests",
                   "Requests older than the user's newest request when they arrived (ignored)")
ACC_PENDING = Gauge("team24_online_accuracy_pending_requests",
                    "Users with a request still inside its 60 min window")
ACC_WINDOW = Gauge("team24_online_accuracy_window_eligible_requests",
                   "Matured requests behind the current hit rate (rolling hour)")
LICENSE_COST = Counter("team24_license_cost_usd",
                       "Movie licence cost (USD) of started plays, priced from movies.jsonl")
LICENSE_PLAYS = Counter("team24_license_plays",
                        "Started plays; priced=false: movie has no licence cost in movies.jsonl "
                        "(counted, not charged)", ["priced"])
ATTR_COST = Counter("team24_license_attributed_cost_usd",
                    "Licence cost of plays of a movie in the user's last list served <= 24 h ago")
ATTR_PLAYS = Counter("team24_license_attributed_plays",
                     "Started plays of a movie we recommended to that user in the last 24 h")
LLM_TOKENS = Counter("team24_llm_tokens",
                     "LLM tokens used. We call no LLM: model=\"none\" stays 0 on purpose", ["model"])
MOVIES_PRICED = Gauge("team24_license_movies_priced", "Movies with a licence cost in the table")
MOVIES_LOADED = Gauge("team24_license_movie_table_loaded_timestamp_seconds",
                      "When movies.jsonl was last (re)loaded (0 = never: every play unpriced)")
DRIFT_SCORE = Gauge("team24_drift_score",
                    "Total variation distance, current hour vs the frozen reference "
                    "(absent while there is no reference or too few samples)",
                    ["source", "feature"])
DRIFT_FLAG = Gauge("team24_drift_flag",
                   "1 when the score is >= threshold and above the permutation-null noise "
                   "(W5 rule), else 0", ["source", "feature"])
DRIFT_NOISE = Gauge("team24_drift_noise_p99",
                    "99th percentile of the distance expected with no drift at these sample sizes",
                    ["source", "feature"])
DRIFT_SAMPLES = Gauge("team24_drift_window_samples", "Observations in the current window",
                      ["source", "feature"])
DRIFT_THRESHOLD = Gauge("team24_drift_threshold", "Total-variation threshold", ["source"])
DRIFT_REF_PROGRESS = Gauge("team24_drift_reference_progress",
                           "Share of the baseline collected (1 = frozen)", ["source"])
DRIFT_REF_PERSISTED = Gauge("team24_drift_reference_persisted",
                            "1 when the reference/checkpoint is on disk and survives a restart",
                            ["source"])
LLM_TOKENS.labels("none")
PUBLISH_INTERVAL = 15.0     # seconds of wall clock between gauge refreshes
DRIFT_INTERVAL = 60.0       # ... and between drift evaluations (permutation null: ~50 ms)


class Publisher:
    """Copies Continuous' totals into Prometheus counters (as deltas) and
    refreshes its gauges. Counters restart with the process like the others."""

    def __init__(self, cont, clock=time.time):
        self.cont, self.clock = cont, clock
        self._last = {}
        self._gauges_at = self._drift_at = None
        DRIFT_THRESHOLD.labels(DRIFT_SOURCE).set(cont.drift.threshold)

    def _delta(self, key, total, counter, *labels):
        delta = total - self._last.get(key, 0)
        self._last[key] = total
        if delta > 0:
            (counter.labels(*labels) if labels else counter).inc(delta)

    def counters(self):
        acc, cost = self.cont.accuracy, self.cont.cost
        self._delta("elig", acc.eligible_total, ACC_ELIGIBLE)
        self._delta("hits", acc.hits_total, ACC_HITS)
        self._delta("evict", acc.evicted_total, ACC_EVICTED)
        self._delta("late", acc.late_total, ACC_LATE)
        self._delta("pp", cost.plays_priced, LICENSE_PLAYS, "true")
        self._delta("pu", cost.plays_unpriced, LICENSE_PLAYS, "false")
        self._delta("cost", cost.cost_usd, LICENSE_COST)
        self._delta("ap", cost.attributed_plays, ATTR_PLAYS)
        self._delta("ac", cost.attributed_cost_usd, ATTR_COST)

    def gauges(self, force=False):
        now = self.clock()
        if not force and self._gauges_at is not None and now - self._gauges_at < PUBLISH_INTERVAL:
            return
        self._gauges_at = now
        self.cont.movies.maybe_reload()
        movies = self.cont.movies
        MOVIES_PRICED.set(len(movies.costs))
        MOVIES_LOADED.set(movies.loaded_at or 0)
        acc = self.cont.accuracy
        rate, eligible, _hits = acc.rate()
        ACC_PENDING.set(len(acc.pending))
        ACC_WINDOW.set(eligible)
        if rate is None:
            _remove(ONLINE_ACCURACY, ACCURACY_METRIC)
        else:
            ONLINE_ACCURACY.labels(ACCURACY_METRIC).set(rate)
        drift = self.cont.drift
        DRIFT_REF_PROGRESS.labels(DRIFT_SOURCE).set(drift.progress())
        DRIFT_REF_PERSISTED.labels(DRIFT_SOURCE).set(1 if drift.persisted else 0)
        if drift.frozen and (force or self._drift_at is None
                             or now - self._drift_at >= DRIFT_INTERVAL):
            self._drift_at = now
            for feature, row in drift.evaluate().items():
                labels = (DRIFT_SOURCE, feature)
                DRIFT_SAMPLES.labels(*labels).set(row.get("current_n", 0))
                if row["status"] == "insufficient_data" or row["total_variation"] is None:
                    for g in (DRIFT_SCORE, DRIFT_FLAG, DRIFT_NOISE):
                        _remove(g, *labels)
                    continue
                DRIFT_SCORE.labels(*labels).set(row["total_variation"])
                DRIFT_FLAG.labels(*labels).set(1 if row["status"] == "drift" else 0)
                DRIFT_NOISE.labels(*labels).set(row.get("noise_p99", 0.0))


def _remove(gauge, *labels):
    try:
        gauge.remove(*labels)
    except KeyError:
        pass


def build_continuous(env=os.environ, clock=time.time):
    """Continuous trackers configured from the environment."""
    movies = MovieTable(env.get("MOVIES_PATH", "/data/movies.jsonl"), clock=clock)
    start = int(env.get("PLAY_START_MINUTE", "1"))
    return Continuous(
        movies,
        OnlineAccuracy(start_minute=start,
                       max_pending=int(env.get("ACCURACY_MAX_PENDING", "200000")),
                       min_eligible=int(env.get("ACCURACY_MIN_ELIGIBLE", "200"))),
        CostTracker(movies, start_minute=start),
        DriftMonitor(movies, env.get("DRIFT_STATE_PATH", "/state/drift_reference.json") or None,
                     baseline_seconds=float(env.get("DRIFT_BASELINE_SECONDS", "21600")),
                     window_seconds=float(env.get("DRIFT_WINDOW_SECONDS", "3600")),
                     threshold=float(env.get("DRIFT_THRESHOLD", "0.2")), clock=clock))


# Pre-create the series alerts divide by, so "no 200s at all" reads as 0, not "no data".
for _s in KNOWN_STATUSES + (OTHER_STATUS,):
    REQUESTS.labels(_s)
for _r in ERROR_REASONS:
    ERRORS.labels(_r)
for _t in EVENT_TYPES:
    EVENTS.labels(_t)
for _m in MALFORMED_REASONS:
    MALFORMED_LINES.labels(_m)
for _s in range(1, 11):
    RATINGS.labels(str(_s))
PERSONALIZATION.set(float("nan"))
LAG.set(float("nan"))


def init_partition_series(partition):
    """Export 0 for a partition's counters before anything happens, so the
    first skipped batch shows up in increase() instead of being the series'
    first sample."""
    for counter in (DECODE_ERRORS, POISON_BATCHES, SKIPPED):
        counter.labels(str(partition))


class Health:
    """Timestamps the gauges, the watchdog and --healthcheck are derived from."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.started = clock()
        self.last_poll_ok = None     # poll() returned without raising
        self.last_poll_failed = False  # the most recent poll() raised
        self.last_broker = None      # records arrived, or an offsets request succeeded
        self.last_progress = None    # records delivered, or caught up (lag 0)

    def poll_ok(self, got_records):
        now = self.clock()
        self.last_poll_ok = now
        self.last_poll_failed = False
        if got_records:
            self.last_broker = self.last_progress = now

    def poll_failed(self):
        self.last_poll_failed = True

    def broker_ok(self, caught_up=False):
        now = self.clock()
        self.last_broker = now
        if caught_up:
            self.last_progress = now

    def progress_time(self):
        return self.last_progress if self.last_progress is not None else self.started

    def broker_time(self):
        return self.last_broker if self.last_broker is not None else self.started

    def connected(self, max_age=CONNECTED_MAX_AGE):
        now = self.clock()
        if self.last_poll_ok is None or self.last_broker is None:
            return 0.0
        if self.last_poll_failed:
            return 0.0
        if now - self.last_poll_ok > max_age or now - self.last_broker > max_age:
            return 0.0
        return 1.0


HEALTH = Health()
CONNECTED.set_function(HEALTH.connected)
LAST_PROGRESS.set_function(HEALTH.progress_time)
LAST_BROKER.set_function(HEALTH.broker_time)


class Recorder:
    """Applies Observations to the metrics. Separate from Kafka for testing."""

    def __init__(self, window_seconds=300.0, max_future_seconds=600.0, clock=time.time,
                 max_window_items=50_000, continuous=None):
        self.window = PersonalizationWindow(window_seconds, max_items=max_window_items)
        # In tests (and by default) no movie table and no reference file: costs are
        # unpriced and drift is in memory only.
        self.publisher = Publisher(continuous if continuous is not None else Continuous(),
                                   clock)
        self.max_future_seconds = float(max_future_seconds)
        self.clock = clock
        self.newest_event_time = None

    def record(self, obs):
        EVENTS.labels(obs.type).inc()
        if obs.type == MALFORMED:
            MALFORMED_LINES.labels(obs.reason or UNPARSED).inc()
            return

        t = obs.event_time
        if t is not None and t > self.clock() + self.max_future_seconds:
            FUTURE_EVENTS.inc()  # e.g. a 2099 line: would pin the window and last_event
            t = None
        if t is not None:
            if self.newest_event_time is None or t > self.newest_event_time:
                self.newest_event_time = t
                LAST_EVENT.set(t)
            self.window.advance(t)  # every event moves the window, not only 200s

        if obs.type == RATE and obs.rating is not None:
            RATINGS.labels(str(obs.rating)).inc()
        elif obs.type == RECOMMENDATION:
            REQUESTS.labels(status_label(obs.status)).inc()
            if obs.status == "200":
                if obs.latency_ms is not None:
                    LATENCY.observe(obs.latency_ms)
                self.window.add(t, obs.results)
            else:
                ERRORS.labels(obs.reason or "other").inc()
        if t is not None:
            ratio = self.window.ratio()
            PERSONALIZATION.set(ratio if ratio is not None else float("nan"))
            WINDOW_ITEMS.set(len(self.window))
            self.publisher.cont.observe(obs, t)
            self.publisher.counters()
            self.publisher.gauges()


    def tick(self):
        """Refresh the gauges between events (rate-limited), so they follow
        event time even when the stream goes quiet."""
        self.publisher.gauges()


class PoisonGuard:
    """Counts decode failures per record batch; says when to give up on one."""

    def __init__(self, retries=5):
        self.retries = max(1, int(retries))
        self._attempts = {}  # (topic, partition, base_offset) -> failed attempts

    def failed(self, tp, base_offset, last_offset, exc):
        """Record one failed decode. True = skip the batch now."""
        key = (tp.topic, tp.partition, base_offset)
        n = self._attempts.get(key, 0) + 1
        part = str(tp.partition)
        DECODE_ERRORS.labels(part).inc()
        if n < self.retries:
            self._attempts[key] = n
            log.warning("cannot decode batch %s offsets %d-%d (attempt %d/%d): %s: %s",
                        tp, base_offset, last_offset, n, self.retries, type(exc).__name__, exc)
            return False
        self._attempts.pop(key, None)
        POISON_BATCHES.labels(part).inc()
        SKIPPED.labels(part).inc(last_offset - base_offset + 1)
        log.error("SKIPPING undecodable batch %s offsets %d-%d after %d attempts: %s: %s",
                  tp, base_offset, last_offset, n, type(exc).__name__, exc)
        return True

    def decoded(self, tp, base_offset):
        """A batch of tp decoded: forget failures of batches before it (moved past)."""
        if self._attempts:
            for key in [k for k in self._attempts
                        if k[:2] == (tp.topic, tp.partition) and k[2] < base_offset]:
                del self._attempts[key]


def _guarded_unpack(fetcher, tp, records, guard):
    """Drop-in for kafka-python-ng 2.2.x Fetcher._unpack_message_set.

    Same records out, but a batch whose payload cannot be decoded no longer
    aborts the whole fetch. Until guard says skip, unpacking stops cleanly at
    that batch (records before it are delivered, the next fetch starts at
    it); then the batch is skipped. Batch extent comes from the header, which
    is read before the payload is decompressed.
    """
    from kafka.consumer.fetcher import ConsumerRecord

    state = fetcher._subscriptions.assignment[tp]
    batch = records.next_batch()
    while batch is not None:
        previous = state.last_offset_from_message_batch
        try:
            base = batch.base_offset
            last = base + batch.last_offset_delta
        except AttributeError:  # legacy (v0/v1) batch: extent unknown
            base = last = None
        if last is not None:
            # The fetcher moves its position past this offset on the next request.
            state.last_offset_from_message_batch = last
        try:
            out = []
            for record in batch:
                key_size = len(record.key) if record.key is not None else -1
                value_size = len(record.value) if record.value is not None else -1
                headers = record.headers
                header_size = sum(
                    len(h_key.encode("utf-8")) + (len(h_val) if h_val is not None else 0)
                    for h_key, h_val in headers) if headers else -1
                out.append(ConsumerRecord(
                    tp.topic, tp.partition, record.offset, record.timestamp,
                    record.timestamp_type,
                    fetcher._deserialize(fetcher.config['key_deserializer'], tp.topic, record.key),
                    fetcher._deserialize(fetcher.config['value_deserializer'], tp.topic,
                                         record.value),
                    headers, record.checksum, key_size, value_size, header_size))
        except Exception as exc:  # any decode failure makes it a poison batch
            if base is None:
                raise
            if guard.failed(tp, base, last, exc):
                batch = records.next_batch()
                continue
            state.last_offset_from_message_batch = previous  # retry this batch next fetch
            return
        if base is not None:
            guard.decoded(tp, base)
        yield from out
        batch = records.next_batch()


def install_poison_guard(consumer, guard):
    """Patch this consumer's fetcher. False if the library internals differ."""
    fetcher = getattr(consumer, "_fetcher", None)
    subs = getattr(fetcher, "_subscriptions", None)
    if fetcher is None or subs is None or not hasattr(fetcher, "_unpack_message_set"):
        log.warning("kafka-python internals changed: undecodable batches will not be skipped")
        return False
    fetcher._unpack_message_set = functools.partial(_guarded_unpack, fetcher, guard=guard)
    return True


class LagMonitor(threading.Thread):
    """Computes lag with its own client, independent of the main poll loop.

    lag = sum over partitions of end_offset - max(committed, consumed position).
    A consumer stuck on a batch shows its real, growing lag.
    """

    def __init__(self, stop, bootstrap, topic, group_id, health, positions, interval=15.0):
        super().__init__(name="lag-monitor", daemon=True)
        self.stop, self.bootstrap, self.topic, self.group_id = stop, bootstrap, topic, group_id
        self.health, self.positions, self.interval = health, positions, interval

    def run(self):
        from kafka import KafkaConsumer
        backoff = 5.0
        while not self.stop.is_set():
            client = None
            try:
                client = KafkaConsumer(bootstrap_servers=self.bootstrap, group_id=self.group_id,
                                       enable_auto_commit=False, request_timeout_ms=20000,
                                       metadata_max_age_ms=30000)
                backoff = 5.0
                while not self.stop.is_set():
                    self.update(client)
                    self.stop.wait(self.interval)
            except Exception as exc:
                LAG.set(float("nan"))
                log.warning("lag monitor: %s: %s; retrying in %.0fs",
                            type(exc).__name__, exc, backoff)
                self.stop.wait(backoff)
                backoff = min(backoff * 2, 60.0)
            finally:
                if client is not None:
                    try:
                        client.close(autocommit=False)
                    except Exception:
                        pass

    def update(self, client):
        lag = compute_lag(client, self.topic, self.positions)
        if lag is None:
            LAG.set(float("nan"))
            self.health.broker_ok()
        else:
            LAG.set(lag)
            self.health.broker_ok(caught_up=(lag == 0))
        return lag


def compute_lag(client, topic, positions):
    """Total lag, or None if no partition has a known position yet."""
    from kafka import TopicPartition
    parts = client.partitions_for_topic(topic)
    if not parts:
        raise RuntimeError(f"no metadata for topic {topic}")
    tps = [TopicPartition(topic, p) for p in sorted(parts)]
    end = client.end_offsets(tps)
    total, known = 0, False
    for tp in tps:
        candidates = [o for o in (positions.get(tp), client.committed(tp)) if o is not None]
        if not candidates or tp not in end:
            continue
        known = True
        total += max(0, end[tp] - max(candidates))
    return total if known else None


def _make_assign_listener(get_consumer, topic, group_id):
    """Where a partition without a committed offset starts.

    The consumer uses auto_offset_reset="earliest", which is right for a
    partition added to the topic later (its earliest offset is its first
    message). Only on the very first start of the group (no committed offset
    on any partition) do the partitions that exist then start at the end, so
    the exporter does not replay the topic's whole retention.
    """
    from kafka import ConsumerRebalanceListener, TopicPartition

    state = {}

    class _Listener(ConsumerRebalanceListener):
        def on_partitions_revoked(self, revoked):
            pass

        def on_partitions_assigned(self, assigned):
            for tp in assigned:
                init_partition_series(tp.partition)
            consumer = get_consumer()
            try:
                if "fresh" not in state:
                    parts = set(consumer.partitions_for_topic(topic) or ()) | {
                        tp.partition for tp in assigned}
                    state["initial"] = parts
                    state["fresh"] = all(consumer.committed(TopicPartition(topic, p)) is None
                                         for p in parts)
                    if state["fresh"]:
                        log.info("new consumer group %s: starting at the latest offsets",
                                 group_id)
                for tp in assigned:
                    if (state["fresh"] and tp.partition in state["initial"]
                            and consumer.committed(tp) is None):
                        consumer.seek_to_end(tp)
            except Exception as exc:
                log.warning("offset check on assignment failed: %s", exc)

    return _Listener()


def _skip_stuck(consumer, stuck_at, step):
    """Fallback when poll keeps raising and the batch extent is unknown:
    move every partition that has not advanced forward by `step` messages."""
    skipped = 0
    for tp, pos in stuck_at.items():
        try:
            now_pos, high = consumer.position(tp), consumer.highwater(tp)
        except Exception:
            continue
        if now_pos != pos or high is None or high <= pos:
            continue
        target = min(pos + step, high)
        consumer.seek(tp, target)
        POISON_BATCHES.labels(str(tp.partition)).inc()
        SKIPPED.labels(str(tp.partition)).inc(target - pos)
        skipped += target - pos
        log.error("poll keeps failing at %s offset %d: skipping to %d", tp, pos, target)
    return skipped


def consume_forever(stop, bootstrap, topic, group_id, recorder, health=HEALTH,
                    poison_retries=5, positions=None):
    from kafka import KafkaConsumer  # imported here so tests need no Kafka lib

    positions = {} if positions is None else positions
    guard = PoisonGuard(poison_retries)
    backoff = 1.0
    while not stop.is_set():
        consumer = None
        try:
            log.info("connecting to %s topic=%s group=%s", bootstrap, topic, group_id)
            consumer = KafkaConsumer(
                bootstrap_servers=bootstrap,
                group_id=group_id,
                auto_offset_reset="earliest",   # for partitions added later; see listener
                enable_auto_commit=True,
                auto_commit_interval_ms=5000,
                request_timeout_ms=30000,
                session_timeout_ms=20000,
                heartbeat_interval_ms=5000,
                reconnect_backoff_max_ms=30000,
                max_poll_records=MAX_POLL_RECORDS,
                metadata_max_age_ms=30000,
            )
            install_poison_guard(consumer, guard)
            consumer.subscribe([topic], listener=_make_assign_listener(
                lambda consumer=consumer: consumer, topic, group_id))
            failures, stuck_at, first_failure, step = 0, None, None, 1
            last_malformed_log = 0.0
            while not stop.is_set():
                try:
                    batches = consumer.poll(timeout_ms=1000)
                except Exception as exc:
                    health.poll_failed()
                    POLL_ERRORS.labels(type(exc).__name__).inc()
                    failures += 1
                    if failures == 1:
                        first_failure = time.monotonic()
                        stuck_at = {}
                        for tp in consumer.assignment():
                            try:
                                stuck_at[tp] = consumer.position(tp)
                            except Exception:
                                pass
                    log.warning("poll failed (%d in a row): %s: %s",
                                failures, type(exc).__name__, exc)
                    if failures >= poison_retries and time.monotonic() - first_failure >= 30:
                        if _skip_stuck(consumer, stuck_at, step):
                            step = min(step * 2, 10_000)
                        failures = 0
                    elif failures >= 4 * poison_retries:
                        raise  # recreate the consumer
                    stop.wait(min(2.0 ** failures, 10.0))
                    continue
                failures, step = 0, 1
                got = False
                for tp, records in batches.items():
                    if not records:
                        continue
                    got = True
                    for rec in records:
                        obs = classify(rec.value)
                        recorder.record(obs)
                        if obs.type == MALFORMED and time.monotonic() - last_malformed_log > 60:
                            last_malformed_log = time.monotonic()  # at most one sample a minute
                            log.info("malformed line (%s, sample): %r", obs.reason,
                                     (rec.value or b"")[:300])
                    positions[tp] = records[-1].offset + 1
                health.poll_ok(got)
                recorder.tick()
                backoff = 1.0  # a successful poll resets the backoff
        except Exception as exc:
            health.poll_failed()
            log.warning("kafka error (%s: %s); retrying in %.0fs",
                        type(exc).__name__, exc, backoff)
            stop.wait(backoff)
            backoff = min(backoff * 2, 60.0)
        finally:
            if consumer is not None:
                try:
                    consumer.close()
                except Exception:
                    pass


def only_loopback(sys_class_net="/sys/class/net"):
    """True if the network namespace has no interface but lo (tunnel restarted)."""
    try:
        names = os.listdir(sys_class_net)
    except OSError:
        return False
    return bool(names) and all(n == "lo" for n in names)


def watchdog(stop, health, exit_after, exit_holder, interval=15.0, clock=time.time,
             netns_check=only_loopback):
    """Ask the process to exit when the network is gone for good."""
    lo_only = 0
    while not stop.wait(interval):
        lo_only = lo_only + 1 if netns_check() else 0
        reason = None
        if lo_only >= 2:
            reason = "network namespace has only lo (the kafka-tunnel container restarted)"
        elif exit_after > 0 and clock() - health.broker_time() > exit_after:
            reason = f"no broker contact for {clock() - health.broker_time():.0f}s"
        if reason:
            log.error("exiting with code %d so Docker restarts the exporter: %s",
                      EXIT_CODE_NO_NETWORK, reason)
            exit_holder.append(EXIT_CODE_NO_NETWORK)
            stop.set()
            return


def _metric_value(text, name):
    for line in text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    return None


def healthcheck(env=os.environ, now=time.time):
    """0 if the exporter serves metrics, made progress recently and the broker
    port is reachable from this network namespace; 1 otherwise."""
    port = int(env.get("EXPORTER_PORT", "9108"))
    max_stall = float(env.get("HEALTH_MAX_STALL_SECONDS", "300"))
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=4) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception as exc:
        print(f"unhealthy: /metrics unreachable: {exc}")
        return 1
    progress = _metric_value(text, "team24_kafka_exporter_last_progress_timestamp_seconds")
    if progress is None or now() - progress > max_stall:
        print(f"unhealthy: no consumer progress for {now() - (progress or 0):.0f}s")
        return 1
    errors = []
    for server in env.get("KAFKA_BOOTSTRAP", "localhost:9092").split(","):
        host, _, p = server.strip().rpartition(":")
        try:
            socket.create_connection((host or "localhost", int(p)), timeout=3).close()
            print("healthy")
            return 0
        except Exception as exc:
            errors.append(f"{server}: {exc}")
    print("unhealthy: broker unreachable: " + "; ".join(errors))
    return 1


def main():
    if "--healthcheck" in sys.argv[1:]:
        sys.exit(healthcheck())
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("kafka").setLevel(logging.WARNING)
    addr = os.environ.get("EXPORTER_ADDR", "127.0.0.1")
    port = int(os.environ.get("EXPORTER_PORT", "9108"))
    start_http_server(port, addr=addr)
    log.info("metrics on http://%s:%d/metrics", addr, port)

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())

    bootstrap = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")
    topic = os.environ.get("KAFKA_TOPIC", "movielog24")
    group_id = os.environ.get("KAFKA_GROUP_ID", "team24-monitor")
    positions = {}
    exit_holder = []
    LagMonitor(stop, bootstrap, topic, group_id, HEALTH, positions).start()
    threading.Thread(target=watchdog, name="watchdog", daemon=True,
                     args=(stop, HEALTH, float(os.environ.get("EXPORTER_EXIT_AFTER_SECONDS",
                                                              "300")), exit_holder)).start()

    recorder = Recorder(float(os.environ.get("PERSONALIZATION_WINDOW_SECONDS", "300")),
                        float(os.environ.get("MAX_FUTURE_SECONDS", "600")),
                        continuous=build_continuous())
    recorder.publisher.gauges(force=True)
    consumer_thread = threading.Thread(
        target=consume_forever, name="consumer", daemon=True,
        args=(stop, bootstrap, topic, group_id, recorder),
        kwargs={"poison_retries": int(os.environ.get("POISON_RETRIES", "5")),
                "positions": positions})
    consumer_thread.start()
    while not stop.wait(1.0):
        pass
    consumer_thread.join(timeout=15)  # a consumer stuck in a dead namespace may never return
    code = exit_holder[0] if exit_holder else 0
    logging.shutdown()
    os._exit(code)


if __name__ == "__main__":
    main()
