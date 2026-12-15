"""
Ingest step: read the last N messages of our Kafka topic and write
<data>/raw/ratings.csv and <data>/raw/watches.csv.

    python -m pipeline ingest --num-messages 40000000

watches.csv keeps one row per requested minute (timestamp, user_id, movie_id,
minute_segment); pipeline.data.aggregate_watches turns those into
minutes_watched per (user, movie) AFTER the time split, so a watch that spans
the cutoff contributes only its pre-cutoff minutes to training.

The Kafka consumer is injectable: tests pass a fake with the same few methods
(partitions_for_topic, assign, end_offsets, seek, iteration, close).

Prerequisite on the VM: the SSH tunnel (bash scripts/ssh_tunnel.sh).
"""

import argparse
import csv
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone

from pipeline import config, parsing
from pipeline.parsing import MAX_LINE_CHARS, RateEvent, WatchEvent, parse_line

RATINGS_HEADER = ["timestamp", "user_id", "movie_id", "rating"]
WATCHES_HEADER = ["timestamp", "user_id", "movie_id", "minute_segment"]


def make_consumer(bootstrap=None):
    from kafka import KafkaConsumer  # only needed against a real broker
    return KafkaConsumer(
        bootstrap_servers=bootstrap or config.kafka_bootstrap(),
        consumer_timeout_ms=10000,
        # Never silently jump: with the default 'latest', a seek below the
        # log-start offset (retention) moved the position to the END, the
        # first live message then marked the partition done, and ingest
        # committed empty files over the last good data (red-team R01).
        auto_offset_reset="none",
        value_deserializer=lambda m: m.decode("utf-8", errors="replace"),
    )


# kafka-python raises these (by name, so tests need no kafka import) when a
# position falls outside the retained log and auto_offset_reset='none'.
OFFSET_ERRORS = ("OffsetOutOfRangeError", "NoOffsetForPartitionError")
# Fraction of a partition's offsets that may legitimately carry no message
# (transaction control markers, aborted batches, compaction).
DEFAULT_OFFSET_TOLERANCE = 0.01


OFFSETS_FILE = "ingest_offsets.json"


def read_offsets(path, topic=None):
    """{partition: next offset} saved by a previous ingest, or {} (missing, unreadable, other topic)."""
    try:
        with open(path) as f:
            state = json.load(f)
        if topic and state.get("topic") not in (None, topic):
            return {}
        return {int(p): int(o) for p, o in state["partitions"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def write_offsets(path, topic, partitions):
    """Next offset to read per partition (the end offsets this run read up to)."""
    state = {"topic": topic, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "partitions": {str(p): r["end"] for p, r in sorted(partitions.items())}}
    with open(path + ".tmp", "w") as f:
        json.dump(state, f, indent=2)
    os.replace(path + ".tmp", path)


def iter_kafka_lines(consumer, topic, num_messages, report=None,
                     tolerance=DEFAULT_OFFSET_TOLERANCE, resume=None):
    """
    Yield up to num_messages historical lines, spread evenly over partitions,
    stopping at the end offsets seen at startup (never follows the live stream).

    Each partition starts at max(end - per_partition, log-start offset), so a
    request for more than the broker still retains reads what is retained
    instead of falling off the log. After the stream, every partition must
    have yielded (end - start) messages, within `tolerance`; otherwise
    IncompleteIngest is raised and the caller keeps the previous raw files.
    `resume`, if a dict {partition: next offset}, makes each partition start
    where the previous ingest stopped (never earlier than the newest
    num_messages/partitions, never below the log start), so consecutive runs
    neither overlap nor, within that cap, leave a gap; messages skipped
    because the cap or retention got in the way are reported as `gap`.
    `report`, if a dict, receives {partition: {log_start, start, end,
    expected, read}}.
    """
    from kafka import TopicPartition

    partitions = consumer.partitions_for_topic(topic)
    if not partitions:
        raise RuntimeError(f"Kafka topic {topic!r} not found")

    tps = [TopicPartition(topic, p) for p in sorted(partitions)]
    consumer.assign(tps)
    end_offsets = consumer.end_offsets(tps)
    begin = getattr(consumer, "beginning_offsets", None)
    log_start = begin(tps) if begin else {tp: 0 for tp in tps}
    per_partition = max(1, num_messages // len(tps))

    report = {} if report is None else report
    starts, remaining = {}, set()
    for tp in tps:
        end = end_offsets[tp]
        first = log_start.get(tp) or 0
        wanted = max(0, end - per_partition)
        saved = (resume or {}).get(tp.partition)
        if saved is not None and saved <= end:
            wanted = max(wanted, saved)
        start = min(max(wanted, first), end)
        starts[tp.partition] = start
        consumer.seek(tp, start)
        if start < end:
            remaining.add(tp.partition)
        report[tp.partition] = {"log_start": first, "start": start, "end": end,
                                "expected": end - start, "read": 0,
                                "retention_limited": start > wanted,
                                "resumed_from": saved,
                                "gap": max(0, start - saved) if saved is not None else None}
        note = (f" (only {end - start:,} of {per_partition:,} requested still retained; "
                f"log starts at {first:,})" if start > wanted else "")
        print(f"  Partition {tp.partition}: reading offsets {start} to {end}{note}")

    yielded = 0
    last_offset = {}
    try:
        for msg in consumer:
            if not remaining or yielded >= num_messages:
                break
            p = msg.partition
            end = end_offsets.get(TopicPartition(msg.topic, p), float("inf"))
            if msg.offset < starts.get(p, 0):
                raise IncompleteIngest(
                    f"partition {p} returned offset {msg.offset} below the start "
                    f"{starts[p]}: the consumer position was reset")
            last_offset[p] = msg.offset
            if msg.offset >= end - 1:
                remaining.discard(p)
                pause = getattr(consumer, "pause", None)
                if pause:
                    pause(TopicPartition(msg.topic, p))   # stop fetching live traffic
            if msg.offset >= end:
                continue  # arrived after we started: leave it for the next run
            value = msg.value
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            report[p]["read"] += 1
            yielded += 1
            yield value
    except Exception as exc:
        if type(exc).__name__ in OFFSET_ERRORS:
            raise IncompleteIngest(
                f"Kafka offsets out of range ({exc}); retention probably removed data "
                f"while we were reading. Re-run ingest.") from exc
        raise

    # The consumer stopped (consumer_timeout_ms) before every partition reached
    # the end offset seen at startup: a dropped SSH tunnel or a stalled broker.
    # Or a partition yielded fewer messages than its offset range holds. Either
    # must not look like a normal, complete ingest.
    if yielded >= num_messages:
        return
    short = []
    for p, r in sorted(report.items()):
        allowed = int(r["expected"] * tolerance)
        if r["read"] < r["expected"] - allowed:
            short.append(f"partition {p} at offset {last_offset.get(p, 'none')} of {r['end']} "
                         f"({r['read']:,} of {r['expected']:,} messages)")
    if short:
        raise IncompleteIngest("Kafka stopped early: " + ", ".join(short))


class IncompleteIngest(RuntimeError):
    """A partition did not reach its end offset; the raw files were not replaced."""


class QualityGateError(RuntimeError):
    """The ingested data looks broken; the raw files were not replaced."""


class RawWriter:
    """
    Streams parsed rows to ratings.csv.tmp / watches.csv.tmp as they arrive
    (40M messages would be ~10 GB as Python tuples). commit() renames both
    over the real files with os.replace; abort() deletes the temp files, so
    a failed run never clobbers the last good data.
    """

    FILES = (("ratings.csv", RATINGS_HEADER), ("watches.csv", WATCHES_HEADER))

    def __init__(self, raw_dir):
        os.makedirs(raw_dir, exist_ok=True)
        self.final = {name: os.path.join(raw_dir, name) for name, _ in self.FILES}
        self.tmp = {name: path + ".tmp" for name, path in self.final.items()}
        self.handles = {name: open(self.tmp[name], "w", newline="") for name, _ in self.FILES}
        self.writers = {name: csv.writer(f) for name, f in self.handles.items()}
        for name, header in self.FILES:
            self.writers[name].writerow(header)
        self.counts = Counter()

    def write(self, event):
        if isinstance(event, WatchEvent):
            self.writers["watches.csv"].writerow(event)
            self.counts["watches.csv"] += 1
        elif isinstance(event, RateEvent):
            self.writers["ratings.csv"].writerow(event)
            self.counts["ratings.csv"] += 1

    def _close(self):
        for f in self.handles.values():
            if not f.closed:
                f.close()

    def commit(self):
        for f in self.handles.values():
            f.flush()
            os.fsync(f.fileno())
        self._close()
        for name in self.final:
            os.replace(self.tmp[name], self.final[name])
            print(f"Saved {self.counts[name]:,} rows to {self.final[name]}")
        return self.final

    def abort(self):
        self._close()
        for path in self.tmp.values():
            if os.path.exists(path):
                os.remove(path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit()
        else:
            self.abort()
        return False


# MAX_LINE_CHARS (shared with parsing.parse_line, which enforces it too) is the
# cap: longer lines are skipped BEFORE parse_line here and counted as "oversized".


def write_events(lines, writer, progress_every=100_000, max_line_chars=MAX_LINE_CHARS):
    """
    Parse lines and stream ratings/watches to writer; count every event type and failure.

    "malformed" counts every line that produced no event; "oversized" and
    "parse_errors" (parse_line raised, e.g. a 5000-digit rating overflowing
    int()) are the subsets that were skipped rather than parsed.
    """
    stats = Counter()
    start = time.time()
    for n, line in enumerate(lines, 1):
        if line is not None and len(line) > max_line_chars:
            stats["malformed"] += 1
            stats["oversized"] += 1
            continue
        # parse_line no longer raises: it catches conversion failures itself
        # and records them, so a poison line cannot kill an ingest. Read that
        # counter to keep reporting parse_errors separately from ordinary
        # non-matching lines. The try/except stays as a backstop.
        before = parsing.PARSE_ERRORS[0]
        try:
            event = parse_line(line)
        except Exception:
            event = None
            stats["parse_errors"] += 1
        else:
            # Only touch the key when there is something to count: stats is a
            # Counter that callers compare exactly, so a zero entry would
            # change its shape.
            raised = parsing.PARSE_ERRORS[0] - before
            if raised:
                stats["parse_errors"] += raised
        if event is None:
            stats["malformed"] += 1
        else:
            stats[type(event).__name__] += 1
            writer.write(event)
        if progress_every and n % progress_every == 0:
            rate = n / max(time.time() - start, 1e-9)
            print(f"  Processed {n:,} lines ({rate:,.0f}/s) | "
                  f"ratings {stats['RateEvent']:,} | watches {stats['WatchEvent']:,}")
    return stats


# ------------------------------------------------------------- quality gate

STATS_FILE = "ingest_stats.json"
DEFAULT_MAX_MALFORMED_RATIO = 0.05
# A type whose share of the data rows (or, when retention cut the read short,
# whose row count) falls below this fraction of the previous run's is a collapse.
COLLAPSE_FRACTION = 0.5
DATA_FILES = ("ratings.csv", "watches.csv")
EVENT_TYPES = ("WatchEvent", "RateEvent", "AccountEvent", "RecommendationEvent")


def read_stats(raw_dir):
    """The previous run's ingest_stats.json, or None."""
    path = os.path.join(raw_dir, STATS_FILE)
    try:
        with open(path) as f:
            stats = json.load(f)
        return stats if isinstance(stats, dict) else None
    except (OSError, ValueError):
        return None


def count_rows(path):
    """Data rows (lines minus header) of a CSV, counted in binary chunks."""
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            n += chunk.count(b"\n")
    return max(0, n - 1)


def previous_run(raw_dir):
    """
    What the files about to be replaced hold: the recorded stats of the run
    that wrote them, or (first run with this code) their row counts.
    None when there are no previous raw files.
    """
    stats = read_stats(raw_dir)
    if stats and isinstance(stats.get("rows"), dict):
        return stats
    rows = {name: count_rows(os.path.join(raw_dir, name)) for name in DATA_FILES
            if os.path.exists(os.path.join(raw_dir, name))}
    return {"rows": rows, "num_messages": None, "source": "row count"} if rows else None


def quality_problems(report, previous, max_malformed_ratio=DEFAULT_MAX_MALFORMED_RATIO,
                     collapse_fraction=COLLAPSE_FRACTION, check_collapse=True):
    """Reasons not to replace the previous raw files with this run (empty list = OK)."""
    problems = []
    lines, rows = report["lines"], report["rows"]
    if lines == 0:
        return ["read 0 messages"]
    if report["malformed_ratio"] > max_malformed_ratio:
        problems.append(f"{report['malformed']:,} of {lines:,} lines malformed "
                        f"({report['malformed_ratio']:.1%} > {max_malformed_ratio:.1%}); "
                        f"did the log format change?")
    total = sum(rows.get(n, 0) for n in DATA_FILES)
    if total == 0:
        problems.append("no rating or watch events")
    if not previous or problems or not check_collapse:
        return problems

    prev_rows = {n: int(previous["rows"].get(n, 0) or 0) for n in DATA_FILES}
    prev_total = sum(prev_rows.values())
    for name in DATA_FILES:
        if prev_total < 100:
            break
        prev_share = prev_rows[name] / prev_total
        share = rows.get(name, 0) / total
        # Only judge a type we expect a meaningful number of rows of.
        if prev_share * total >= 50 and share < prev_share * collapse_fraction:
            problems.append(f"{name}: {share:.1%} of rating+watch rows this run vs "
                            f"{prev_share:.1%} in the previous raw files")
    prev_requested = previous.get("num_messages")
    shrink_matters = report["retention_limited"] or (
        prev_requested is not None and report["num_messages"] >= prev_requested)
    if shrink_matters and total < prev_total * collapse_fraction:
        why = ("the broker no longer retains the requested messages"
               if report["retention_limited"] else "same or larger request than last run")
        problems.append(f"only {total:,} rating+watch rows vs {prev_total:,} in the previous "
                        f"raw files ({why})")
    return problems


def build_report(stats, rows, partitions, num_messages, ingested_at):
    lines = sum(stats.get(t, 0) for t in EVENT_TYPES) + stats.get("malformed", 0)
    retained = sum(r["expected"] for r in partitions.values())
    return {
        "ingested_at": ingested_at,
        "num_messages": num_messages,
        "lines": lines,
        "events": {t: stats.get(t, 0) for t in EVENT_TYPES},
        "malformed": stats.get("malformed", 0),
        "oversized": stats.get("oversized", 0),
        "parse_errors": stats.get("parse_errors", 0),
        "malformed_ratio": stats.get("malformed", 0) / lines if lines else 0.0,
        "rows": dict(rows),
        "retained_in_range": retained,
        "retention_limited": any(r["retention_limited"] for r in partitions.values()),
        "partitions": {str(p): r for p, r in sorted(partitions.items())},
    }


def write_stats(raw_dir, report):
    path = os.path.join(raw_dir, STATS_FILE)
    with open(path + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(path + ".tmp", path)
    return path


def ingest(num_messages=5_000_000, consumer=None, raw_dir=None, topic=None,
           max_malformed_ratio=DEFAULT_MAX_MALFORMED_RATIO, allow_collapse=False,
           resume_from=None):
    """
    Kafka -> raw CSVs, replaced atomically only on a complete read that passes
    the quality gate (malformed ratio, per-type row collapse vs. the previous
    run). Writes <raw>/ingest_stats.json next to the files. Returns counts.
    """
    topic = topic or config.kafka_topic()
    raw_dir = raw_dir or config.raw_dir()
    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    os.makedirs(raw_dir, exist_ok=True)
    previous = previous_run(raw_dir)
    if consumer is None:
        print(f"Connecting to Kafka at {config.kafka_bootstrap()}, topic {topic}")
        consumer = make_consumer()
    partitions = {}
    writer = RawWriter(raw_dir)
    try:
        resume = read_offsets(resume_from, topic) if resume_from else None
        if resume_from:
            print(f"Resuming from saved offsets {resume or '(none found: reading the newest window)'}")
        stats = write_events(iter_kafka_lines(consumer, topic, num_messages, partitions,
                                              resume=resume), writer)
        print(f"Ratings: {stats['RateEvent']:,} | watch events: {stats['WatchEvent']:,} | "
              f"malformed lines: {stats['malformed']:,}"
              + (f" (oversized {stats['oversized']:,}, parse errors {stats['parse_errors']:,})"
                 if stats["oversized"] or stats["parse_errors"] else ""))
        report = build_report(stats, writer.counts, partitions, num_messages, ingested_at)
        problems = quality_problems(report, previous, max_malformed_ratio,
                                    check_collapse=not allow_collapse)
        if problems:
            raise QualityGateError(
                "ingest quality gate failed, previous raw files kept:\n  - "
                + "\n  - ".join(problems)
                + "\n(override: --max-malformed-ratio / --allow-collapse)")
        writer.commit()
        write_stats(raw_dir, report)
        write_offsets(os.path.join(raw_dir, OFFSETS_FILE), topic, partitions)
    except BaseException:
        writer.abort()
        raise
    finally:
        consumer.close()
    return stats


def add_arguments(parser):
    parser.add_argument("--num-messages", type=int, default=5_000_000,
                        help="Number of messages to read (default: 5M)")
    parser.add_argument("--test", action="store_true",
                        help="Quick test with 1000 messages, written to <data>/raw-test/ "
                             "(never over the real raw files) unless --output is given")
    parser.add_argument("--output", default=None,
                        help="Directory for ratings.csv/watches.csv (default: <data>/raw)")
    parser.add_argument("--max-malformed-ratio", type=float, default=DEFAULT_MAX_MALFORMED_RATIO,
                        help="Refuse to replace the raw files if more lines than this are "
                             "malformed (default 0.05)")
    parser.add_argument("--resume-from", default=None, metavar="OFFSETS_JSON",
                        help="Start each partition where the ingest that wrote this "
                             "ingest_offsets.json stopped (capped at --num-messages)")
    parser.add_argument("--allow-collapse", action="store_true",
                        help="Replace the raw files even if a type's row count collapsed vs. "
                             "the previous run (e.g. a deliberately small ingest)")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ingest ratings and watches from Kafka")
    add_arguments(parser)
    run(parser.parse_args(argv))


def run(args):
    output = getattr(args, "output", None)
    if args.test and not output:
        output = os.path.join(config.data_dir(), "raw-test")
    return ingest(num_messages=1000 if args.test else args.num_messages, raw_dir=output,
                  max_malformed_ratio=getattr(args, "max_malformed_ratio",
                                              DEFAULT_MAX_MALFORMED_RATIO),
                  allow_collapse=getattr(args, "allow_collapse", False),
                  resume_from=getattr(args, "resume_from", None))
