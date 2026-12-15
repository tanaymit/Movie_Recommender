"""
Red-team regressions for pipeline/ingest.py (R01, R01b, R08, R10). No broker:
a fake consumer reproduces kafka-python's behaviour around retention.
"""

import json
import time
from types import SimpleNamespace

import pytest

from pipeline import ingest

TOPIC = "movielog24"


def rating(i, movie="heat+1995"):
    return f"2026-10-01T10:00:00,{i},GET /rate/{movie}=8"


def watch(i, movie="heat+1995"):
    return f"2026-10-01T10:00:00,{i},GET /data/m/{movie}/{i % 90}.mpg"


class OffsetOutOfRangeError(Exception):
    """Same class name kafka-python raises with auto_offset_reset='none'."""


class RetentionConsumer:
    """
    Partitions whose first `log_start[p]` offsets were deleted by retention.

    Like kafka-python with auto_offset_reset='latest' (the old default), a
    seek below the log start silently jumps to the end, so only `live`
    messages (offset >= end) arrive. `gaps[p]` are offsets that carry no
    message (transaction markers, a lost batch). `raise_out_of_range` mimics
    auto_offset_reset='none'.
    """

    def __init__(self, partitions, log_start=None, live=None, gaps=None,
                 raise_out_of_range=False):
        self.partitions = partitions            # {p: [line, ...]} indexed by offset
        self.log_start = log_start or {}
        self.live = live or {}
        self.gaps = gaps or {}
        self.raise_out_of_range = raise_out_of_range
        self.positions = {}
        self.paused = set()
        self.closed = False

    def partitions_for_topic(self, topic):
        return set(self.partitions) if topic == TOPIC else None

    def assign(self, tps):
        pass

    def end_offsets(self, tps):
        return {tp: len(self.partitions[tp.partition]) for tp in tps}

    def beginning_offsets(self, tps):
        return {tp: self.log_start.get(tp.partition, 0) for tp in tps}

    def seek(self, tp, offset):
        self.positions[tp.partition] = offset

    def pause(self, tp):
        self.paused.add(tp.partition)

    def __iter__(self):
        for p, lines in self.partitions.items():
            pos = self.positions.get(p, 0)
            if pos < self.log_start.get(p, 0):
                if self.raise_out_of_range:
                    raise OffsetOutOfRangeError(f"partition {p} offset {pos}")
                pos = len(lines)                # 'latest' reset
            everything = lines + self.live.get(p, [])
            for off in range(pos, len(everything)):
                if off in self.gaps.get(p, ()):
                    continue
                yield SimpleNamespace(topic=TOPIC, partition=p, offset=off,
                                      value=everything[off].encode())

    def close(self):
        self.closed = True


def good_raw(tmp_path, ratings=50_000, watches=0):
    (tmp_path / "ratings.csv").write_text(
        "timestamp,user_id,movie_id,rating\n"
        + "".join(f"2026-09-01T00:00:00,{i},m{i},7\n" for i in range(ratings)))
    if watches:
        (tmp_path / "watches.csv").write_text(
            "timestamp,user_id,movie_id,minute_segment\n"
            + "".join(f"2026-09-01T00:00:00,{i},m{i % 50},{i % 90}\n" for i in range(watches)))
    return {p.name: p.read_text() for p in tmp_path.iterdir()}


def unchanged(tmp_path, before):
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == before


# ------------------------------------------------------------------ R01 / R01b

def test_iter_clamps_start_to_log_start_instead_of_falling_off_the_log():
    lines = [rating(i) for i in range(2000)]
    consumer = RetentionConsumer({0: lines}, log_start={0: 1500}, live={0: [rating(99999)]})
    report = {}
    got = list(ingest.iter_kafka_lines(consumer, TOPIC, num_messages=5000, report=report))
    assert got == lines[1500:]                    # all 500 retained, none of the live line
    assert report[0]["start"] == 1500 and report[0]["retention_limited"]
    assert 0 in consumer.paused                   # stopped fetching after the end offset


def test_retention_cannot_wipe_raw_data(tmp_path):
    """R01: asking for more than retained used to commit EMPTY files with exit 0."""
    before = good_raw(tmp_path)
    consumer = RetentionConsumer({0: [rating(i) for i in range(2000)]}, log_start={0: 1500},
                                 live={0: [rating(99999)]})
    with pytest.raises(ingest.QualityGateError, match="no longer retains"):
        ingest.ingest(num_messages=5000, consumer=consumer, raw_dir=str(tmp_path), topic=TOPIC)
    unchanged(tmp_path, before)                   # 50k good rows kept, no temp files


def test_retention_shrink_can_be_accepted_explicitly(tmp_path):
    good_raw(tmp_path)
    consumer = RetentionConsumer({0: [rating(i) for i in range(2000)]}, log_start={0: 1500})
    stats = ingest.ingest(num_messages=5000, consumer=consumer, raw_dir=str(tmp_path),
                          topic=TOPIC, allow_collapse=True)
    assert stats["RateEvent"] == 500
    assert (tmp_path / "ratings.csv").read_text().count("\n") == 501


def test_out_of_range_during_read_fails_and_keeps_files(tmp_path):
    """auto_offset_reset='none': retention racing the read is an error, not a jump."""
    before = good_raw(tmp_path)

    class Racing(RetentionConsumer):
        def beginning_offsets(self, tps):         # stale answer: data deleted after it
            return {tp: 0 for tp in tps}

    consumer = Racing({0: [rating(i) for i in range(100)]}, log_start={0: 50},
                      raise_out_of_range=True)
    with pytest.raises(ingest.IncompleteIngest, match="out of range"):
        ingest.ingest(num_messages=100, consumer=consumer, raw_dir=str(tmp_path), topic=TOPIC)
    assert consumer.closed
    unchanged(tmp_path, before)


def test_make_consumer_never_auto_resets(monkeypatch):
    import sys
    seen = {}
    fake = SimpleNamespace(KafkaConsumer=lambda **kw: seen.update(kw))
    monkeypatch.setitem(sys.modules, "kafka", fake)
    ingest.make_consumer("127.0.0.1:1")
    assert seen["auto_offset_reset"] == "none"


def test_partition_with_missing_messages_fails(tmp_path):
    """R01b: one partition silently short (a live message marked it done) -> fail."""
    before = good_raw(tmp_path, ratings=4000)
    consumer = RetentionConsumer({0: [rating(i) for i in range(2000)],
                                  1: [rating(i) for i in range(2000)]},
                                 gaps={1: set(range(0, 1990))},   # 10 of 2000 arrive
                                 live={1: [rating(1)]})
    with pytest.raises(ingest.IncompleteIngest, match=r"partition 1 .*10 of 2,000 messages"):
        ingest.ingest(num_messages=4000, consumer=consumer, raw_dir=str(tmp_path), topic=TOPIC)
    unchanged(tmp_path, before)


def test_a_few_offset_gaps_are_tolerated():
    """Transaction markers / compaction leave a handful of empty offsets."""
    consumer = RetentionConsumer({0: [rating(i) for i in range(1000)]}, gaps={0: {10, 500, 999}})
    assert len(list(ingest.iter_kafka_lines(consumer, TOPIC, num_messages=1000))) == 997


# ------------------------------------------------------------------------ R10

def test_format_drift_is_refused_by_the_malformed_gate(tmp_path):
    before = good_raw(tmp_path, ratings=0, watches=100_000)
    lines = []
    for i in range(3000):
        lines.append(f"2026-10-20T10:00:00,{i},GET /data/m/heat+1995/{i % 90}.mp4")   # drifted
        if i % 30 == 0:
            lines.append(rating(i))
    consumer = RetentionConsumer({0: lines})
    with pytest.raises(ingest.QualityGateError, match="malformed"):
        ingest.ingest(num_messages=len(lines), consumer=consumer, raw_dir=str(tmp_path),
                      topic=TOPIC)
    unchanged(tmp_path, before)


def test_per_type_collapse_vs_previous_stats_is_refused(tmp_path):
    """The mix flips (watch lines vanish, a rating flood) although every line parses."""
    lines = [watch(i) for i in range(1, 951)] + [rating(i) for i in range(1, 51)]
    ingest.ingest(num_messages=1000, consumer=RetentionConsumer({0: lines}),
                  raw_dir=str(tmp_path), topic=TOPIC)
    stats = json.loads((tmp_path / ingest.STATS_FILE).read_text())
    assert stats["rows"] == {"ratings.csv": 50, "watches.csv": 950}
    assert stats["lines"] == 1000 and stats["malformed_ratio"] == 0
    assert stats["ingested_at"].endswith("+00:00")
    before = {p.name: p.read_text() for p in tmp_path.iterdir()}

    drifted = [watch(i) for i in range(1, 101)] + [rating(i) for i in range(1, 901)]
    with pytest.raises(ingest.QualityGateError, match="watches.csv: 10.0% of rating"):
        ingest.ingest(num_messages=1000, consumer=RetentionConsumer({0: drifted}),
                      raw_dir=str(tmp_path), topic=TOPIC)
    unchanged(tmp_path, before)

    gone = [f"2026-10-01T10:00:00,{i},GET /create_account" for i in range(1, 951)] + \
        [rating(i) for i in range(1, 51)]
    with pytest.raises(ingest.QualityGateError, match="only 50 rating.watch rows vs 1,000"):
        ingest.ingest(num_messages=1000, consumer=RetentionConsumer({0: gone}),
                      raw_dir=str(tmp_path), topic=TOPIC)
    unchanged(tmp_path, before)


def test_smaller_healthy_ingest_is_not_a_collapse(tmp_path):
    """W8 runs 5M after a 40M ingest: fewer rows, same mix -> accepted."""
    lines = [watch(i) for i in range(1, 951)] + [rating(i) for i in range(1, 51)]
    ingest.ingest(num_messages=1000, consumer=RetentionConsumer({0: lines}),
                  raw_dir=str(tmp_path), topic=TOPIC)
    small = [watch(i) for i in range(1, 96)] + [rating(i) for i in range(1, 6)]
    ingest.ingest(num_messages=100, consumer=RetentionConsumer({0: small}),
                  raw_dir=str(tmp_path), topic=TOPIC)
    assert (tmp_path / "watches.csv").read_text().count("\n") == 96


def test_zero_messages_is_refused(tmp_path):
    before = good_raw(tmp_path)
    with pytest.raises(ingest.QualityGateError, match="read 0 messages"):
        ingest.ingest(num_messages=10, consumer=RetentionConsumer({0: []}),
                      raw_dir=str(tmp_path), topic=TOPIC)
    unchanged(tmp_path, before)


def test_test_flag_writes_raw_test_dir(data_dir, monkeypatch):
    real = (data_dir / "raw" / "ratings.csv").read_text()
    monkeypatch.setattr(ingest, "make_consumer",
                        lambda bootstrap=None: RetentionConsumer({0: [rating(1)]}))
    monkeypatch.setenv("KAFKA_TOPIC", TOPIC)
    ingest.main(["--test"])
    assert (data_dir / "raw" / "ratings.csv").read_text() == real
    assert (data_dir / "raw-test" / "ratings.csv").read_text().count("\n") == 2


# ------------------------------------------------------------------------ R08

def test_oversized_line_is_skipped_without_running_the_regex(tmp_path):
    poison = ("2026-10-01T10:00:00,1,recommendation request h:8082, status 200, result: "
              + "a, " * 300_000 + "x")                      # ~900 KB: minutes in the regex
    writer = ingest.RawWriter(str(tmp_path))
    start = time.time()
    stats = ingest.write_events([poison, rating(1)], writer)
    writer.commit()
    assert time.time() - start < 1
    assert stats["oversized"] == 1 and stats["malformed"] == 1 and stats["RateEvent"] == 1


def test_parse_line_exception_counts_as_malformed(tmp_path):
    """A >4300-digit rating makes int() raise inside parse_line."""
    writer = ingest.RawWriter(str(tmp_path))
    stats = ingest.write_events([f"2026-10-01T10:00:00,1,GET /rate/heat+1995={'9' * 5000}",
                                 rating(2)], writer)
    writer.commit()
    assert stats["parse_errors"] == 1 and stats["malformed"] == 1 and stats["RateEvent"] == 1
