"""Read plain movielog, JSONL exports, or compressed snapshots."""

import gzip
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def open_text(path):
    path = Path(path)
    if path.suffix == ".zst":
        import zstandard

        with zstandard.open(path, "rt", encoding="utf-8") as f:
            yield f
    elif path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield f
    else:
        with path.open(encoding="utf-8") as f:
            yield f


def log_lines(paths):
    for path in paths:
        with open_text(path) as f:
            for line in f:
                if line.startswith("["):
                    try:
                        row = json.loads(line)
                        yield row[2] if isinstance(row, list) and len(row) >= 3 else ""
                    except (ValueError, IndexError):
                        yield ""
                else:
                    yield line.rstrip("\r\n")


def json_records(path):
    with open_text(path) as f:
        for line in f:
            try:
                row = json.loads(line)
                if isinstance(row, dict) and "state" in row and "data" in row:
                    row = row["data"] if row["state"] == "ok" else None
                yield row
            except ValueError:
                yield None


def file_info(path):
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"name": p.name, "bytes": p.stat().st_size, "sha256": h.hexdigest()}


def write_json(path, result):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def service_records(path):
    """Read DQ lines from service stdout; ignore unrelated server logs."""
    with open_text(path) as f:
        for line in f:
            if " DQ " not in line:
                continue
            try:
                yield json.loads(line.split(" DQ ", 1)[1])
            except ValueError:
                yield None
