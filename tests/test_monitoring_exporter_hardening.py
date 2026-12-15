"""Kafka exporter runtime hardening (red-team findings R03, R04, R08, R09, label cardinality).

No broker: record batches are built in memory with kafka-python's record
layer, and the HTTP / TCP checks use local sockets. Pure parsing tests are in
test_monitoring_kafka_exporter.py.
"""

import http.server
import math
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from monitoring.kafka_exporter.parsing import classify, event_time_seconds

prom = pytest.importorskip("prometheus_client")
from monitoring.kafka_exporter import exporter  # noqa: E402

HOST = "17645-team24.isri.cmu.edu:8082"


def value(name, labels=None):
    v = prom.REGISTRY.get_sample_value(name, labels or {})
    return 0.0 if v is None else v


def redos_line(repeats):
    return ("2026-10-25T10:00:00,1,recommendation request s, status 200, result: "
            + "a, status 200, result: " * repeats + "x")


# --- status label cardinality -------------------------------------------------

def test_odd_statuses_do_not_create_series():
    rec = exporter.Recorder()
    for i in range(5000):
        rec.record(classify(f"2026-10-22T03:39:42,1,recommendation request {HOST}, "
                            f"status {1000 + i}, result: x, 3 ms"))
    statuses = {s.labels["status"]
                for m in prom.REGISTRY.collect()
                if m.name == "team24_kafka_recommendation_requests"
                for s in m.samples}
    assert statuses <= {"0", "200", "400", "404", "408", "429", "500", "502", "503", "504",
                        "other"}
    assert value("team24_kafka_recommendation_requests_total", {"status": "other"}) >= 5000


# --- R04: future timestamps and the bounded window -----------------------------

def rec_line(t, results, status=200):
    return (f"{t},1,recommendation request {HOST}, status {status}, "
            f"result: {', '.join(results)}, 50 ms")


def test_future_dated_line_is_ignored_and_counted():
    now = event_time_seconds("2026-10-25T10:00:00")
    rec = exporter.Recorder(300, max_future_seconds=600, clock=lambda: now + 3600)
    before = value("team24_kafka_future_events_total")
    rec.record(classify(rec_line("2099-01-01T00:00:00", ["a", "b"])))
    assert value("team24_kafka_future_events_total") == before + 1
    # 40 min of live traffic; the second half collapses to one list for everyone.
    for i in range(2400):
        t = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now + i))
        rec.record(classify(rec_line(t, ["same"] if i >= 1200 else [f"m{i}"])))
    assert len(rec.window) <= 301
    assert value("team24_kafka_personalization_ratio") < 0.01  # PersonalizationLow can fire
    assert value("team24_kafka_last_event_timestamp_seconds") == pytest.approx(now + 2399)


def test_slightly_ahead_clock_is_still_accepted():
    now = 1_800_000_000.0
    rec = exporter.Recorder(300, max_future_seconds=600, clock=lambda: now)
    before = value("team24_kafka_future_events_total")
    rec.record(classify(rec_line(time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now + 300)),
                                 ["a"])))
    assert value("team24_kafka_future_events_total") == before
    assert len(rec.window) == 1


def test_window_empties_when_200s_stop():
    rec = exporter.Recorder(300, clock=lambda: 2e9)
    rec.record(classify(rec_line("2026-10-25T10:00:00", ["a"])))
    assert value("team24_kafka_personalization_ratio") == 1.0
    rec.record(classify("2026-10-25T10:10:00,1,GET /data/m/heat+1995/1.mpg"))
    assert math.isnan(prom.REGISTRY.get_sample_value("team24_kafka_personalization_ratio"))


def test_malformed_reason_is_counted():
    before = value("team24_kafka_malformed_total", {"reason": "oversize"})
    before_u = value("team24_kafka_malformed_total", {"reason": "unparsed"})
    rec = exporter.Recorder()
    rec.record(classify(redos_line(45_000)))
    rec.record(classify("junk"))
    assert value("team24_kafka_malformed_total", {"reason": "oversize"}) == before + 1
    assert value("team24_kafka_malformed_total", {"reason": "unparsed"}) == before_u + 1


# --- R03: undecodable record batches -------------------------------------------

def _batch(base, values, compression):
    """One v2 record batch. Values are padded so the codec really compresses
    (the builder stores a batch uncompressed when that is smaller)."""
    from kafka.record.default_records import DefaultRecordBatchBuilder
    values = [v + b" " * 200 for v in values]
    b = DefaultRecordBatchBuilder(magic=2, compression_type=compression, is_transactional=False,
                                  producer_id=-1, producer_epoch=-1, base_sequence=-1,
                                  batch_size=1 << 20)
    for i, v in enumerate(values):
        b.append(i, timestamp=None, key=None, value=v, headers=[])
    raw = bytearray(b.build())
    assert int.from_bytes(raw[21:23], "big") & 0x07 == compression
    raw[0:8] = base.to_bytes(8, "big")  # base offset, as the broker assigns it (not in the CRC)
    return bytes(raw)


def _fake_fetcher(tp):
    state = SimpleNamespace(last_offset_from_message_batch=None)
    return SimpleNamespace(_subscriptions=SimpleNamespace(assignment={tp: state}),
                           config={"key_deserializer": None, "value_deserializer": None},
                           _deserialize=lambda f, topic, b: b), state


def test_poison_batch_is_retried_then_skipped(monkeypatch):
    from kafka import TopicPartition, codec
    from kafka.record.memory_records import MemoryRecords

    tp = TopicPartition("t", 3)
    good1 = [b"g1-%d" % i for i in range(3)]
    poison = [b"p-%d" % i for i in range(4)]
    good2 = [b"g2-%d" % i for i in range(2)]
    raw = _batch(0, good1, 1) + _batch(3, poison, 2) + _batch(7, good2, 1)  # gzip, snappy, gzip
    monkeypatch.setattr(codec, "has_snappy", lambda: False)  # "no library for this codec"

    guard = exporter.PoisonGuard(retries=3)
    fetcher, state = _fake_fetcher(tp)
    before_p = value("team24_kafka_poison_batches_total", {"partition": "3"})
    before_s = value("team24_kafka_skipped_messages_total", {"partition": "3"})
    before_e = value("team24_kafka_batch_decode_errors_total", {"partition": "3"})
    for attempt in (1, 2):
        out = list(exporter._guarded_unpack(fetcher, tp, MemoryRecords(raw), guard))
        assert [r.value.rstrip() for r in out] == good1  # good records before the batch still arrive
        assert state.last_offset_from_message_batch == 2  # next fetch retries the batch
    out = list(exporter._guarded_unpack(fetcher, tp, MemoryRecords(raw), guard))
    assert [r.value.rstrip() for r in out] == good1 + good2
    assert [r.offset for r in out] == [0, 1, 2, 7, 8]
    assert value("team24_kafka_poison_batches_total", {"partition": "3"}) == before_p + 1
    assert value("team24_kafka_skipped_messages_total", {"partition": "3"}) == before_s + 4
    assert value("team24_kafka_batch_decode_errors_total", {"partition": "3"}) == before_e + 3


def test_poison_batch_alone_advances_past_it(monkeypatch):
    from kafka import TopicPartition, codec
    from kafka.record.memory_records import MemoryRecords

    tp = TopicPartition("t", 0)
    raw = _batch(10, [b"p"] * 5, 2)
    monkeypatch.setattr(codec, "has_snappy", lambda: False)
    guard = exporter.PoisonGuard(retries=1)
    fetcher, state = _fake_fetcher(tp)
    assert list(exporter._guarded_unpack(fetcher, tp, MemoryRecords(raw), guard)) == []
    # kafka-python moves the fetch position to last_offset_from_message_batch + 1.
    assert state.last_offset_from_message_batch == 14


def test_corrupt_payload_is_a_poison_batch():
    from kafka import TopicPartition
    from kafka.record.memory_records import MemoryRecords

    tp = TopicPartition("t", 0)
    raw = bytearray(_batch(0, [b"x"] * 5, 1))
    raw[-20] ^= 0xFF  # flip a byte inside the gzip payload
    guard = exporter.PoisonGuard(retries=1)
    fetcher, state = _fake_fetcher(tp)
    assert list(exporter._guarded_unpack(fetcher, tp, MemoryRecords(bytes(raw)), guard)) == []
    assert state.last_offset_from_message_batch == 4


def test_successful_decode_resets_attempts():
    from kafka import TopicPartition
    guard = exporter.PoisonGuard(retries=2)
    tp = TopicPartition("t", 0)
    assert guard.failed(tp, 0, 9, ValueError("x")) is False
    guard.decoded(tp, 0)  # an earlier good batch in the same fetch: keep counting
    assert guard.failed(tp, 0, 9, ValueError("x")) is True
    assert guard.failed(tp, 20, 29, ValueError("x")) is False
    guard.decoded(tp, 30)  # moved past it (e.g. seek): forget
    assert guard.failed(tp, 20, 29, ValueError("x")) is False


def test_guard_installs_on_the_pinned_kafka_python():
    from kafka import KafkaConsumer
    # api_version given: no broker contact in the constructor.
    c = KafkaConsumer(bootstrap_servers="127.0.0.1:1", api_version=(2, 5), group_id="t")
    try:
        assert exporter.install_poison_guard(c, exporter.PoisonGuard())
        assert c._fetcher._unpack_message_set.func is exporter._guarded_unpack
    finally:
        c.close()


# --- lag, connected, watchdog, healthcheck -------------------------------------

class FakeLagClient:
    def __init__(self, end, committed):
        self.end, self.committed_offsets = end, committed

    def partitions_for_topic(self, topic):
        return set(self.end)

    def end_offsets(self, tps):
        return {tp: self.end[tp.partition] for tp in tps}

    def committed(self, tp):
        return self.committed_offsets.get(tp.partition)


def test_lag_uses_committed_or_position_whichever_is_ahead():
    from kafka import TopicPartition
    client = FakeLagClient({0: 100, 1: 50, 2: 10}, {0: 40, 1: 50})
    positions = {TopicPartition("t", 0): 60}
    assert exporter.compute_lag(client, "t", positions) == 40  # p0: 100-60, p1: 0, p2 unknown


def test_lag_unknown_without_any_position():
    assert exporter.compute_lag(FakeLagClient({0: 5}, {}), "t", {}) is None


def test_lag_monitor_marks_progress_only_when_caught_up():
    clock = [1000.0]
    h = exporter.Health(clock=lambda: clock[0])
    mon = exporter.LagMonitor(threading.Event(), "x", "t", "g", h, {})
    clock[0] = 1010
    assert mon.update(FakeLagClient({0: 100}, {0: 40})) == 60
    assert h.last_broker == 1010 and h.last_progress is None
    clock[0] = 1020
    mon.update(FakeLagClient({0: 100}, {0: 100}))
    assert h.last_progress == 1020


def test_connected_needs_poll_success_and_broker_contact():
    clock = [0.0]
    h = exporter.Health(clock=lambda: clock[0])
    assert h.connected() == 0  # nothing yet (the old exporter said 1 here)
    h.poll_ok(got_records=False)
    assert h.connected() == 0  # empty polls while the broker is unreachable
    h.broker_ok()
    assert h.connected() == 1
    clock[0] = 5
    h.poll_failed()  # e.g. undecodable batch on every poll
    assert h.connected() == 0
    h.poll_ok(got_records=True)
    assert h.connected() == 1
    clock[0] = 100
    assert h.connected() == 0  # stale


def test_watchdog_exits_when_namespace_is_lo_only():
    stop, holder = threading.Event(), []
    exporter.watchdog(stop, exporter.Health(), 0, holder, interval=0.01,
                      netns_check=lambda: True)
    assert holder == [3] and stop.is_set()


def test_watchdog_exits_after_sustained_broker_loss():
    clock = [0.0]
    h = exporter.Health(clock=lambda: clock[0])
    stop, holder = threading.Event(), []

    def tick():
        clock[0] += 100
        return False

    exporter.watchdog(stop, h, 300, holder, interval=0.01, clock=lambda: clock[0],
                      netns_check=tick)
    assert holder == [3] and clock[0] > 300


def test_only_loopback(tmp_path):
    (tmp_path / "lo").mkdir()
    assert exporter.only_loopback(str(tmp_path))
    (tmp_path / "eth0").mkdir()
    assert not exporter.only_loopback(str(tmp_path))
    assert not exporter.only_loopback(str(tmp_path / "missing"))


@pytest.fixture
def metrics_server():
    body = {"text": ""}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = body["text"].encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], body
    srv.shutdown()


def test_healthcheck(metrics_server):
    port, body = metrics_server
    broker = socket.socket()
    broker.bind(("127.0.0.1", 0))
    broker.listen()
    bport = broker.getsockname()[1]
    env = {"EXPORTER_PORT": str(port), "KAFKA_BOOTSTRAP": f"127.0.0.1:{bport}",
           "HEALTH_MAX_STALL_SECONDS": "300"}
    body["text"] = "team24_kafka_exporter_last_progress_timestamp_seconds 1000.0\n"
    assert exporter.healthcheck(env, now=lambda: 1100) == 0
    assert exporter.healthcheck(env, now=lambda: 1400) == 1  # no progress for 400 s
    broker.close()
    assert exporter.healthcheck(env, now=lambda: 1100) == 1  # tunnel gone from this netns
    body["text"] = "other_metric 1\n"
    assert exporter.healthcheck(env, now=lambda: 1100) == 1
