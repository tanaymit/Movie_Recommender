"""Kafka ingest with a fake consumer (pipeline/ingest.py). No broker needed."""

import csv
from types import SimpleNamespace

import pytest

from pipeline import ingest

TOPIC = "movielog24"


class FakeConsumer:
    """The handful of KafkaConsumer methods ingest uses, over in-memory partitions."""

    def __init__(self, partitions, live=None):
        self.partitions = partitions          # {partition: [line, ...]}
        self.live = live or {}                # lines that "arrive" after startup
        self.positions = {}
        self.closed = False

    def partitions_for_topic(self, topic):
        return set(self.partitions) if topic == TOPIC else None

    def assign(self, tps):
        self.assigned = tps

    def end_offsets(self, tps):
        return {tp: len(self.partitions[tp.partition]) for tp in tps}

    def seek(self, tp, offset):
        self.positions[tp.partition] = offset

    def __iter__(self):
        for p, lines in self.partitions.items():
            everything = lines + self.live.get(p, [])
            for off in range(self.positions.get(p, 0), len(everything)):
                yield SimpleNamespace(topic=TOPIC, partition=p, offset=off,
                                      value=everything[off].encode())

    def close(self):
        self.closed = True


LINES = [
    "2026-10-01T10:00:00,1,GET /data/m/heat+1995/0.mpg",
    "2026-10-01T10:00:01,1,GET /data/m/heat+1995/1.mpg",
    "2026-10-01T10:00:02,1,GET /rate/heat+1995=8",
    "2026-10-01T10:00:03,2,GET /create_account",
    "2026-10-01T10:00:04,2,recommendation request host:8082, status 200, result: a, b, 12 ms",
    "corrupted line",
]


def test_write_events_streams_and_counts_every_type(tmp_path):
    writer = ingest.RawWriter(str(tmp_path))
    stats = ingest.write_events(LINES, writer)
    writer.commit()
    assert stats == {"WatchEvent": 2, "RateEvent": 1, "AccountEvent": 1,
                     "RecommendationEvent": 1, "malformed": 1}
    with open(tmp_path / "ratings.csv") as f:
        assert list(csv.reader(f))[1:] == [["2026-10-01T10:00:02", "1", "heat+1995", "8"]]


def test_rows_are_written_as_they_arrive_not_buffered(tmp_path):
    """Item 2a: memory must not grow with the number of messages."""
    writer = ingest.RawWriter(str(tmp_path))

    def lines():
        yield LINES[0]
        writer.handles["watches.csv"].flush()
        # The first row is already on disk while the stream is still running.
        assert (tmp_path / "watches.csv.tmp").read_text().count("\n") == 2
        yield LINES[1]

    ingest.write_events(lines(), writer)
    writer.commit()
    assert not (tmp_path / "watches.csv.tmp").exists()


def test_iter_kafka_lines_reads_tail_and_stops_at_end_offsets():
    consumer = FakeConsumer({0: ["old0", "a0", "b0"], 1: ["old1", "a1", "b1"]},
                            live={0: ["live0"]})
    lines = list(ingest.iter_kafka_lines(consumer, TOPIC, num_messages=4))
    assert sorted(lines) == ["a0", "a1", "b0", "b1"]   # 2 per partition, none of the live line


def test_iter_kafka_lines_respects_num_messages():
    consumer = FakeConsumer({0: [f"l{i}" for i in range(10)]})
    assert len(list(ingest.iter_kafka_lines(consumer, TOPIC, num_messages=3))) == 3


def test_iter_kafka_lines_missing_topic():
    with pytest.raises(RuntimeError):
        list(ingest.iter_kafka_lines(FakeConsumer({0: []}), "other", 10))


def test_ingest_writes_raw_csvs(tmp_path):
    consumer = FakeConsumer({0: LINES})
    # 1 of 6 lines is malformed on purpose: far above the 5% production gate.
    stats = ingest.ingest(num_messages=100, consumer=consumer, raw_dir=str(tmp_path), topic=TOPIC,
                          max_malformed_ratio=0.5)
    assert consumer.closed
    assert stats["malformed"] == 1
    with open(tmp_path / "watches.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ingest.WATCHES_HEADER
    assert rows[1] == ["2026-10-01T10:00:00", "1", "heat+1995", "0"]
    with open(tmp_path / "ratings.csv") as f:
        assert list(csv.reader(f))[1:] == [["2026-10-01T10:00:02", "1", "heat+1995", "8"]]


def test_ingest_uses_config_topic_and_dir(data_dir, monkeypatch):
    monkeypatch.setenv("KAFKA_TOPIC", TOPIC)
    monkeypatch.setattr(ingest, "make_consumer", lambda bootstrap=None: FakeConsumer({0: LINES}))
    before = (data_dir / "raw" / "ratings.csv").read_text()
    ingest.main(["--test", "--max-malformed-ratio", "0.5"])
    # --test never replaces the real raw files: it writes to <data>/raw-test/.
    assert (data_dir / "raw-test" / "ratings.csv").read_text().count("\n") == 2
    assert (data_dir / "raw" / "ratings.csv").read_text() == before


def test_partition_that_stops_early_fails_and_keeps_old_files(tmp_path):
    """Item 2b/2c: a tunnel drop must not look like a complete ingest or clobber data."""
    (tmp_path / "ratings.csv").write_text("old ratings\n")
    (tmp_path / "watches.csv").write_text("old watches\n")

    class DroppingConsumer(FakeConsumer):
        def __iter__(self):
            for i, msg in enumerate(super().__iter__()):
                if i == 2:
                    return            # consumer_timeout after the tunnel died
                yield msg

    consumer = DroppingConsumer({0: LINES})
    with pytest.raises(ingest.IncompleteIngest, match="partition 0 at offset 1 of 6"):
        ingest.ingest(num_messages=100, consumer=consumer, raw_dir=str(tmp_path), topic=TOPIC)
    assert consumer.closed
    assert (tmp_path / "ratings.csv").read_text() == "old ratings\n"
    assert (tmp_path / "watches.csv").read_text() == "old watches\n"
    assert not list(tmp_path.glob("*.tmp"))


def test_crash_mid_stream_removes_temp_files(tmp_path):
    def lines():
        yield LINES[0]
        raise ConnectionError("broker gone")

    with pytest.raises(ConnectionError):
        with ingest.RawWriter(str(tmp_path)) as writer:
            ingest.write_events(lines(), writer)
    assert list(tmp_path.iterdir()) == []
