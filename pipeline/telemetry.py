"""Freeze a bounded Kafka snapshot without committing consumer offsets."""

import argparse
import gzip
import json
import time
from pathlib import Path

from pipeline import config
from pipeline.snapshot import file_info, write_json


def capture(consumer, topic, per_partition, output, idle_seconds=30):
    from kafka import TopicPartition

    if per_partition < 1:
        raise ValueError("per-partition must be positive")
    path = Path(output)
    manifest_path = Path(str(path) + ".manifest.json")
    if path.exists() or manifest_path.exists():
        raise ValueError("snapshot already exists")
    partitions = consumer.partitions_for_topic(topic)
    if not partitions:
        raise ValueError("topic has no partitions")
    tps = [TopicPartition(topic, n) for n in sorted(partitions)]
    consumer.assign(tps)
    ends, earliest = consumer.end_offsets(tps), consumer.beginning_offsets(tps)
    starts = {tp: max(earliest[tp], ends[tp] - per_partition) for tp in tps}
    manifest = {
        "topic": topic,
        "complete": False,
        "partitions": {
            str(tp.partition): {
                "start_offset": starts[tp],
                "end_offset_exclusive": ends[tp],
                "records": 0,
            }
            for tp in tps
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = set(tps)
    for tp in tps:
        consumer.seek(tp, starts[tp])
        if starts[tp] == ends[tp]:
            pending.remove(tp)
    tmp = Path(str(path) + ".partial")
    last_progress = time.monotonic()
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as out:
            while pending:
                batches = consumer.poll(timeout_ms=1000, max_records=10000)
                progress = False
                for tp, messages in batches.items():
                    if tp not in pending:
                        continue
                    for msg in messages:
                        if not starts[tp] <= msg.offset < ends[tp]:
                            continue
                        value = (
                            msg.value.decode("utf-8", errors="replace")
                            if isinstance(msg.value, bytes)
                            else msg.value
                        )
                        out.write(
                            json.dumps(
                                [msg.offset, msg.timestamp, value, None, tp.partition]
                            )
                            + "\n"
                        )
                        row = manifest["partitions"][str(tp.partition)]
                        row["records"] += 1
                        row.setdefault("first_broker_timestamp_ms", msg.timestamp)
                        row["last_broker_timestamp_ms"] = msg.timestamp
                        progress = True
                for tp in list(pending):
                    if consumer.position(tp) >= ends[tp]:
                        pending.remove(tp)
                        consumer.pause(tp)
                        progress = True
                if progress:
                    last_progress = time.monotonic()
                if time.monotonic() - last_progress > idle_seconds:
                    raise TimeoutError(
                        "Kafka snapshot incomplete; keep .partial for inspection"
                    )
        tmp.replace(path)
        manifest["complete"] = True
        manifest["file"] = file_info(path)
        write_json(manifest_path, manifest)
        return manifest
    except Exception:
        write_json(manifest_path, manifest)
        raise


def add_arguments(p):
    p.add_argument("--output", required=True, help="New .jsonl.gz file")
    p.add_argument("--per-partition", type=int, default=1000000)


def run(args):
    from kafka import KafkaConsumer

    consumer = KafkaConsumer(
        bootstrap_servers=config.kafka_bootstrap(),
        enable_auto_commit=False,
        group_id=None,
        auto_offset_reset="none",
        request_timeout_ms=30000,
    )
    try:
        result = capture(
            consumer, config.kafka_topic(), args.per_partition, args.output
        )
        print(json.dumps(result))
        return result
    finally:
        consumer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_arguments(p)
    run(p.parse_args())
