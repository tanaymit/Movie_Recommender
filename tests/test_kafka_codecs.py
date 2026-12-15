"""
Every Kafka consumer must decode every compression codec the broker allows.

The course switched movielog24 to lz4 during M2, and kafka-python silently
lacks a codec unless its library is installed: the consumer then fails with
UnsupportedCodecError (the pipeline ingest) or stalls on the batch (the
exporter). These tests build real record batches with each codec and read
them back through kafka-python's record layer, the same path the consumers
use, so a missing library fails CI instead of production.
"""
import os
import re

import pytest

from kafka import codec
from kafka.record.default_records import DefaultRecordBatchBuilder
from kafka.record.memory_records import MemoryRecords

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Kafka's compression attribute values (lowest 3 bits of the batch attributes).
CODECS = {"none": 0, "gzip": 1, "snappy": 2, "lz4": 3, "zstd": 4}
LINE = b"2026-10-25T10:00:00,68291,GET /data/m/the+matrix+1999/12.mpg"
# The libraries kafka-python needs for snappy, lz4 and zstd (gzip is stdlib).
CODEC_PACKAGES = {"lz4", "zstandard", "python-snappy"}


def batch(compression_type, values):
    builder = DefaultRecordBatchBuilder(
        magic=2, compression_type=compression_type, is_transactional=False,
        producer_id=-1, producer_epoch=-1, base_sequence=-1, batch_size=1 << 20)
    for offset, value in enumerate(values):
        builder.append(offset, timestamp=None, key=None, value=value, headers=[])
    return bytes(builder.build())


@pytest.mark.parametrize("name", ["gzip", "snappy", "lz4", "zstd"])
def test_codec_library_installed(name):
    assert getattr(codec, f"has_{name}")(), f"kafka-python cannot decode {name}"


@pytest.mark.parametrize("name", sorted(CODECS))
def test_record_batch_round_trip(name):
    values = [LINE + str(i).encode() for i in range(50)]
    raw = batch(CODECS[name], values)
    # Attributes sit at bytes 21-22 of a v2 batch; check the batch really is
    # compressed with this codec (read-back resets compression_type to 0).
    assert int.from_bytes(raw[21:23], "big") & 0x07 == CODECS[name]
    assert [r.value for r in MemoryRecords(raw).next_batch()] == values


def test_snappy_xerial_framing():
    # Java producers frame snappy with the xerial header.
    data = LINE * 20
    assert codec.snappy_decode(codec.snappy_encode(data, xerial_compatible=True)) == data


def _packages(path):
    names = set()
    with open(os.path.join(ROOT, path)) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                names.add(re.split(r"[<>=!~\[ ]", line, 1)[0].lower())
    return names


@pytest.mark.parametrize("path", ["requirements.txt", "monitoring/kafka_exporter/requirements.txt"])
def test_requirements_list_codec_libraries(path):
    missing = CODEC_PACKAGES - _packages(path)
    assert not missing, f"{path} lacks Kafka codec libraries: {sorted(missing)}"
