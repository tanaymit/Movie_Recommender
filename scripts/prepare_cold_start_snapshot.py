"""Split Kafka events by time, then aggregate distinct movie-minute requests."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
from pathlib import Path
import pickle
import time

import orjson
import zstandard


def window_for(stamp, validation_start, test_start):
    return 0 if stamp < validation_start else (1 if stamp < test_start else 2)


def scan(job):
    number, root, files, out, validation_start, test_start = job
    root = Path(root)
    movies = (root / "ids/movies-unique.txt").read_text().splitlines()
    assert len(movies) <= 65536
    movie_index = {mid: i for i, mid in enumerate(movies)}
    windows = [dict(watches={}, ratings=set(), seen=set(), signups=set()) for _ in range(3)]
    counts = Counter()
    last = time.monotonic()
    for file in files:
        with (root / file).open("rb") as source:
            with zstandard.ZstdDecompressor().stream_reader(source) as stream:
                for line in io.BufferedReader(stream):
                    counts["records"] += 1
                    value = orjson.loads(line)[2]
                    if not isinstance(value, str):
                        counts["unparsed"] += 1
                        continue
                    fields = value.split(",", 2)
                    if len(fields) != 3 or not fields[1].isdigit():
                        counts["unparsed"] += 1
                        continue
                    stamp, uid, event = fields
                    uid = int(uid)
                    window = windows[window_for(stamp, validation_start, test_start)]
                    if event.startswith("GET /data/m/"):
                        mid, minute = event[12:].rsplit("/", 1)
                        if mid not in movie_index or not minute.endswith(".mpg") or not minute[:-4].isdigit():
                            counts["invalid_watch"] += 1
                            continue
                        minute = int(minute[:-4])
                        if minute > 10000:
                            counts["invalid_watch"] += 1
                            continue
                        pair = (uid << 16) | movie_index[mid]
                        window["seen"].add(uid)
                        window["watches"][pair] = window["watches"].get(pair, 0) | (1 << minute)
                        counts["watch_events"] += 1
                    elif event.startswith("GET /rate/"):
                        mid, rating = event[10:].rsplit("=", 1)
                        pair = (uid << 16) | movie_index[mid]
                        window["seen"].add(uid)
                        # Retain all rating pairs for popularity/cold membership.
                        window.setdefault("rated_pairs", set()).add(pair)
                        if int(rating) >= 6:
                            window["ratings"].add(pair)
                        counts["rating_events"] += 1
                    elif event.startswith("GET /create_account"):
                        window["signups"].add(uid)
                        counts["signup_events"] += 1
        if time.monotonic() - last > 25:
            print(json.dumps({"worker": number, "records": counts["records"]}), flush=True)
            last = time.monotonic()
    path = Path(out) / f"worker-{number}.pkl"
    with path.open("wb") as f:
        pickle.dump((windows, counts), f, protocol=5)
    return str(path)


def prepare(root, out, workers=4, validation_start="2026-09-23T00:00:00", test_start="2026-09-25T00:00:00"):
    out.mkdir(parents=True, exist_ok=True)
    chunks = json.loads((root / "chunks.json").read_text())
    started = time.monotonic()
    jobs = [(i, str(root), [c["file"] for c in chunks[i::workers]], str(out), validation_start, test_start)
            for i in range(workers)]
    combined = [dict(watches={}, ratings=set(), seen=set(), signups=set(), rated_pairs=set()) for _ in range(3)]
    counts = Counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for future in as_completed([executor.submit(scan, job) for job in jobs]):
            path = Path(future.result())
            with path.open("rb") as f:
                windows, part_counts = pickle.load(f)
            counts.update(part_counts)
            for dest, source in zip(combined, windows):
                for pair, bits in source["watches"].items():
                    dest["watches"][pair] = dest["watches"].get(pair, 0) | bits
                for key in ("ratings", "seen", "signups", "rated_pairs"):
                    dest[key].update(source.get(key, set()))
            del windows
            path.unlink()  # Remove the merged worker file.
    expected = json.loads((root / "manifest.json").read_text())["records"]
    assert counts["records"] == expected, (counts["records"], expected)
    for window in combined:
        window["watches"] = {pair: bits.bit_count() for pair, bits in window["watches"].items()}
    manifest = dict(source=str(root), counts=dict(counts), validation_start=validation_start,
                    test_start=test_start, elapsed_seconds=time.monotonic()-started,
                    windows=[{k: len(v) for k, v in w.items()} for w in combined],
                    note="Individual events split before distinct-minute aggregation; metadata captured later.")
    result = dict(movies=(root / "ids/movies-unique.txt").read_text().splitlines(), windows=combined,
                  manifest=manifest)
    with (out / "windows.pkl").open("wb") as f:
        pickle.dump(result, f, protocol=5)
    (out / "preparation.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    prepare(args.snapshot.resolve(), args.output.resolve(), args.workers)
