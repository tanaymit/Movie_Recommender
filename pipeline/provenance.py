"""Training input fingerprints and read-only request lookup."""
import csv
import glob
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from pipeline import config


def fingerprint(path):
    path = Path(path)
    if not path.is_file():
        return {"available": False, "name": path.name}
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    result = {"available": True, "name": path.name, "sha256": digest.hexdigest(),
              "bytes": before.st_size}
    if path.suffix == '.csv':
        count, low, high = 0, None, None
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                count += 1
                ts = row.get('timestamp')
                if ts:
                    low = min(low, ts) if low else ts
                    high = max(high, ts) if high else ts
        result.update(rows=count, min_event_time=low, max_event_time=high)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'input changed while fingerprinting: {path.name}')
    return result


def training_identity(train_data, split_meta, raw_dir=None):
    raw_dir = Path(raw_dir or config.raw_dir())
    actual = {}
    for key in ('ratings', 'watches'):
        digest = hashlib.sha256()
        for row in train_data[key]:
            digest.update((json.dumps(list(row), separators=(',', ':'), default=str) + '\n').encode())
        actual[key] = {"rows": len(train_data[key]), "sha256": digest.hexdigest(),
                       "encoding": "ordered JSON arrays, compact UTF-8, one newline per row"}
    offsets = raw_dir / 'ingest_offsets.json'
    return {"captured_at": datetime.now(timezone.utc).isoformat(),
            "processed_inputs": actual, "split": split_meta,
            "raw_files": {name: fingerprint(raw_dir / name)
                          for name in ('ratings.csv', 'watches.csv', 'movies.jsonl')},
            "kafka_offsets": json.loads(offsets.read_text()) if offsets.is_file() else None,
            "note": "Processed hashes identify exact model inputs; raw files identify the source snapshot. Hashes alone do not retain its contents."}


def lookup(log_dir, models_dir, request_id=None, user_id=None, at=None):
    if not request_id and (user_id is None or at is None):
        raise ValueError('provide request-id or user-id and exact at timestamp')
    matches = {}
    for path in sorted(glob.glob(os.path.join(str(log_dir), '*.jsonl'))):
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if ((request_id and row.get('request_id') == request_id) or
                    (not request_id and str(row.get('user_id')) == str(user_id) and row.get('ts') == at)):
                    matches[json.dumps(row, sort_keys=True)] = row
    if len(matches) != 1:
        raise ValueError(f'expected one request; found {len(matches)}')
    row = next(iter(matches.values()))
    version = row.get('model_version')
    if not version or Path(version).name != version or version in ('.', '..'):
        raise ValueError('invalid model version in request log')
    bundle = Path(models_dir) / version
    md_path = bundle / 'metadata.json'
    if not md_path.is_file():
        return {"request": row, "complete": False, "missing": ['bundle metadata'],
                "metadata_path": str(md_path)}
    md = json.loads(md_path.read_text())
    model = md.get('model') or {}
    training_data = md.get('training_data') or model.get('training_data')
    missing = [] if training_data else ['training-data identity (legacy bundle)']
    if not model.get('git_commit'):
        missing.append('training code commit')
    return {"request": row, "complete": not missing, "missing": missing,
            "metadata_path": str(md_path), "model_version": version,
            "pipeline_commit": model.get('git_commit'), "git_dirty": model.get('git_dirty'),
            "training_data": training_data, "artifact_hashes": md.get('files'),
            "cold_start": md.get('cold_start'),
            "evidence_stamp": model.get('version'),
            "note": "Live profile DB can refresh independently of the model; its exact historical contents are not reconstructed by this lookup."}


def add_arguments(p):
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--request-id')
    group.add_argument('--user-id')
    p.add_argument('--at')
    p.add_argument('--request-log', required=True)
    p.add_argument('--models-dir', default=os.path.join(config.models_dir(), 'serving'))
    p.add_argument('--output')


def run(args):
    result = lookup(args.request_log, args.models_dir, args.request_id, args.user_id, args.at)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + '\n')
    print(text)
    return result
