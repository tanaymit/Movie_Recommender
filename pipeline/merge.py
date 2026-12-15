"""
Merge step: fold a freshly ingested window into the rolling raw data.

    python -m pipeline merge-raw --new <data>/raw.new [--window-days 7] [--max-watch-events 40000000]

A scheduled retrain must not train on just the newest few hours, so each run
ingests only what is NEW (pipeline ingest --resume-from, per-partition
offsets, so consecutive windows neither overlap nor, within the per-run cap,
leave a gap) into a staging directory. That ingest passes its own quality
gate; only then does this step append it to <data>/raw, so a bad ingest never
pollutes the history.

The merged files keep a rolling window ending at the newest event:
  * at most --window-days of event time, and
  * at most --max-watch-events watch rows (the newest). Peak RAM of
    split/train is linear in watch rows (about 6.3 GB at 39.5 M, measured),
    so this cap, not the day count, is what binds at the course stream's
    ~1,000 messages/s. Ratings (about 0.5 % of the rows) are cut at the same
    instant as watches: the split puts its cutoff inside the ratings span
    and keeps only watches before it, so the two spans must coincide.
Exact duplicate rows in the overlap with what is already there are dropped
(a re-read after a crash, or a first run without saved offsets).

Watch compaction (--compact-watches, on in the scheduled retrain). The stream has
one watch row per watched MINUTE, so 40 M rows held only ~24 h and the
"7-day" window was really one day. Compaction folds the rows of one
(user, movie, clock hour) into one row
    timestamp = LAST event of the bucket, minute_segment = max segment, minutes = distinct segments
(~50x fewer rows), so the event-time window binds again. Consumers sum `minutes`
(pipeline.data.aggregate_watches) instead of counting distinct segments. Using the
LAST timestamp keeps the split leak-free: a bucket that straddles the split
cutoff is excluded whole, so a pair active at the cutoff loses at most that
hour's pre-cutoff minutes; nothing after the cutoff ever leaks into training.
A minute re-requested in two different hours counts twice (rare stream repeats).

Everything streams line by line with constant memory. The previous files stay
as hard links in <data>/raw.prev/ (the rollback copy); the new
ingest_stats.json and ingest_offsets.json replace the old ones LAST.
"""

import argparse
import json
import os
import shutil
from datetime import datetime, timedelta, timezone

from pipeline import config
from pipeline.ingest import OFFSETS_FILE, STATS_FILE

FILES = ("ratings.csv", "watches.csv")
DEFAULT_WINDOW_DAYS = 7
DEFAULT_MAX_WATCH_EVENTS = 40_000_000
MAX_OVERLAP_ROWS = 5_000_000
COMPACT_HEADER = b"timestamp,user_id,movie_id,minute_segment,minutes\n"
COMPACT_LAG_HOURS = 2     # buckets this many clock hours behind the newest row are final


class MergeError(RuntimeError):
    pass


def ts_of(line):
    """The 'YYYY-MM-DDTHH:MM:SS' timestamp of a data row as 19 bytes, or None (header, garbage).

    The stream also writes minute-precision stamps ('YYYY-MM-DDTHH:MM,...', ~1.3 % of rows on
    2026-11-24); those are valid events and read as HH:MM:00 (they used to be dropped silently)."""
    head = line[:19]
    if not (head[:4].isdigit() and head[4:5] == b"-" and head[10:11] == b"T"
            and head[13:14] == b":" and head[11:13].isdigit() and head[14:16].isdigit()):
        return None
    if len(head) == 19 and head[16:17] == b":" and head[17:19].isdigit():
        return head
    if line[16:17] == b",":
        return head[:16] + b":00"
    return None


def parse(ts):
    return datetime.strptime(ts.decode(), "%Y-%m-%dT%H:%M:%S")


def rows(path):
    """Yield (ts, line) of the data rows of a CSV, skipping the header and malformed lines."""
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        for line in f:
            ts = ts_of(line)
            if ts is not None:
                yield ts, line if line.endswith(b"\n") else line + b"\n"


def header_of(path):
    with open(path, "rb") as f:
        return f.readline()


def span(path):
    """(min ts, max ts, rows) of a CSV's data rows."""
    lo = hi = None
    n = 0
    for ts, _ in rows(path):
        lo = ts if lo is None or ts < lo else lo
        hi = ts if hi is None or ts > hi else hi
        n += 1
    return lo, hi, n


def is_compact(path):
    """True if a watches CSV already has the compacted 5-column layout."""
    if not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        return f.readline().rstrip(b"\r\n").endswith(b",minutes")


def compact_watches(src, dst):
    """Per-minute watches CSV -> one row per (user, movie, clock hour). Streams; returns stats.

    Kafka interleaves partitions, so rows arrive only roughly in time order: a bucket is
    written once the newest row is COMPACT_LAG_HOURS clock hours past it. A row for an hour
    that was already written starts a new bucket (counted as `late_rows`)."""
    open_hours = {}          # hour -> {(user, movie): [last_ts, max_seg, set(segments)]}
    flushed_upto = None      # newest hour already written
    stats = {"rows_in": 0, "rows_out": 0, "bad_rows": 0, "late_rows": 0}

    def flush(out, hours):
        nonlocal flushed_upto
        batch = []
        for h in hours:
            for (u, m), (last, mx, segs) in open_hours.pop(h).items():
                batch.append((last, u, m, mx, len(segs)))
            flushed_upto = h if flushed_upto is None or h > flushed_upto else flushed_upto
        batch.sort(key=lambda r: r[0])
        for last, u, m, mx, n in batch:
            out.write(b"%s,%s,%s,%d,%d\n" % (last, u, m, mx, n))
        stats["rows_out"] += len(batch)

    with open(dst, "wb") as out:
        out.write(COMPACT_HEADER)
        for ts, line in rows(src):
            parts = line.rstrip(b"\r\n").split(b",")
            if len(parts) != 4 or not parts[3].strip().isdigit() or not parts[1] or not parts[2]:
                stats["bad_rows"] += 1
                continue
            stats["rows_in"] += 1
            hour, u, m, seg = ts[:13], parts[1], parts[2], int(parts[3])
            if flushed_upto is not None and hour <= flushed_upto:
                stats["late_rows"] += 1
            bucket = open_hours.setdefault(hour, {}).get((u, m))
            if bucket is None:
                open_hours[hour][(u, m)] = [ts, seg, {seg}]
            else:
                if ts > bucket[0]:
                    bucket[0] = ts
                if seg > bucket[1]:
                    bucket[1] = seg
                bucket[2].add(seg)
            if len(open_hours) > COMPACT_LAG_HOURS:
                hours = sorted(open_hours)
                flush(out, hours[:-COMPACT_LAG_HOURS])
        flush(out, sorted(open_hours))
    return stats


def ensure_compact(path, tmp_dir):
    """Compact a per-minute watches CSV in place (no-op if missing or already compact)."""
    if not os.path.exists(path) or is_compact(path):
        return None
    tmp = os.path.join(tmp_dir, os.path.basename(path) + ".compact")
    stats = compact_watches(path, tmp)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    return stats


def merge_file(name, new_dir, raw_dir, day_start, tmp_dir, old_override=None):
    """Existing rows >= day_start, then the new rows minus exact duplicates. Returns (tmp path, stats)."""
    old, new = old_override or os.path.join(raw_dir, name), os.path.join(new_dir, name)
    new_lo, new_hi, new_rows = span(new)
    seen = set()
    if os.path.exists(old) and new_lo is not None:
        for ts, line in rows(old):
            if ts >= new_lo:
                seen.add(hash(line))
                if len(seen) > MAX_OVERLAP_ROWS:
                    raise MergeError(f"{name}: more than {MAX_OVERLAP_ROWS:,} rows overlap the new "
                                     f"window; refusing to merge (re-ingest without --resume-from "
                                     f"into a clean raw dir)")
    out = os.path.join(tmp_dir, name + ".merge")
    kept_old = kept_new = dup = 0
    old_hi = None
    with open(out, "wb") as f:
        f.write(header_of(new))
        for ts, line in rows(old):
            if ts >= day_start:
                f.write(line)
                kept_old += 1
            old_hi = ts if old_hi is None or ts > old_hi else old_hi
        for ts, line in rows(new):
            if hash(line) in seen:
                dup += 1
                continue
            f.write(line)
            kept_new += 1
    return out, {"old_rows_kept": kept_old, "new_rows_added": kept_new, "duplicates_dropped": dup,
                 "new_rows_read": new_rows, "new_first": new_lo and new_lo.decode(),
                 "old_newest": old_hi and old_hi.decode()}


def nth_from_end_ts(path, n):
    """Timestamp of the n-th newest-by-position data row of a CSV."""
    ring = [None] * n
    i = 0
    for ts, _ in rows(path):
        ring[i % n] = ts
        i += 1
    return ring[i % n] if i >= n else None


def trim(src, dst, start):
    """Copy a CSV keeping rows with ts >= start. Returns rows kept."""
    kept = 0
    with open(src, "rb") as f, open(dst, "wb") as out:
        out.write(f.readline())
        for line in f:
            ts = ts_of(line)
            if ts is not None and ts >= start:
                out.write(line if line.endswith(b"\n") else line + b"\n")
                kept += 1
    return kept


def merge_raw(new_dir, raw_dir=None, window_days=DEFAULT_WINDOW_DAYS,
              max_watch_events=DEFAULT_MAX_WATCH_EVENTS, keep_prev=True, compact=False):
    raw_dir = raw_dir or config.raw_dir()
    if window_days <= 0 or max_watch_events <= 0:
        raise MergeError("--window-days and --max-watch-events must be positive")
    for name in FILES:
        if not os.path.exists(os.path.join(new_dir, name)):
            raise MergeError(f"{new_dir}/{name} is missing: nothing to merge")
    os.makedirs(raw_dir, exist_ok=True)
    tmp = os.path.join(raw_dir, ".merge-tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        compaction = {}
        old_w, new_w_path = os.path.join(raw_dir, "watches.csv"), os.path.join(new_dir, "watches.csv")
        if compact or is_compact(old_w) or is_compact(new_w_path):
            # Both sides must share one layout; the first compacting run converts the history once.
            # The history is compacted into tmp and swapped in below with the merged result,
            # so a failure leaves <raw> untouched.
            st = ensure_compact(new_w_path, tmp)
            if st:
                compaction["new"] = st
            if os.path.exists(old_w) and not is_compact(old_w):
                hist = os.path.join(tmp, "history-watches.csv")
                compaction["history"] = compact_watches(old_w, hist)
                old_w = hist
        _, new_hi_w, new_w = span(os.path.join(new_dir, "watches.csv"))
        _, new_hi_r, new_r = span(os.path.join(new_dir, "ratings.csv"))
        his = [t for t in (new_hi_w, new_hi_r) if t]
        if not his or new_w + new_r == 0:
            raise MergeError("the new ingest holds no events: nothing to merge")
        newest = max(his)
        day_start = (parse(newest) - timedelta(days=window_days)).strftime("%Y-%m-%dT%H:%M:%S").encode()

        merged, stats = {}, {}
        for name in FILES:
            merged[name], stats[name] = merge_file(name, new_dir, raw_dir, day_start, tmp,
                                                   old_override=old_w if name == "watches.csv" else None)

        start = day_start
        n_watch = stats["watches.csv"]["old_rows_kept"] + stats["watches.csv"]["new_rows_added"]
        capped = n_watch > max_watch_events
        if capped:
            start = max(start, nth_from_end_ts(merged["watches.csv"], max_watch_events))
        final = {}
        for name in FILES:
            final[name] = os.path.join(tmp, name + ".final")
            stats[name]["rows"] = trim(merged[name], final[name], start)
            os.unlink(merged[name])

        gap = None
        old_hi, new_lo = stats["watches.csv"]["old_newest"], stats["watches.csv"]["new_first"]
        if old_hi and new_lo:
            gap = round((parse(new_lo.encode()) - parse(old_hi.encode())).total_seconds() / 3600, 2)
        summary = {
            "merged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "window_days": window_days, "max_watch_events": max_watch_events,
            "window_start": start.decode(), "window_end": newest.decode(),
            "bound_by": "max-watch-events" if capped else "window-days",
            "gap_hours_before_new_data": gap, "files": stats,
            "watches_compacted": bool(compaction) or is_compact(os.path.join(new_dir, "watches.csv")),
            "compaction": compaction,
        }
        if gap is not None and gap > 1:
            print(f"WARNING: the new window starts {gap:.1f} h after the existing data ended; "
                  f"events in between were never ingested (raise --num-messages or run more often)")

        if keep_prev:
            prev = os.path.join(os.path.dirname(raw_dir.rstrip("/")), "raw.prev")
            shutil.rmtree(prev, ignore_errors=True)
            os.makedirs(prev)
            for name in (*FILES, STATS_FILE, OFFSETS_FILE):
                src = os.path.join(raw_dir, name)
                if os.path.exists(src):
                    os.link(src, os.path.join(prev, name))
        for name in FILES:
            os.chmod(final[name], 0o644)
            os.replace(final[name], os.path.join(raw_dir, name))
        ingest_stats = os.path.join(new_dir, STATS_FILE)
        if os.path.exists(ingest_stats):
            with open(ingest_stats) as f:
                report = json.load(f)
            report["merge"] = summary
            with open(os.path.join(raw_dir, STATS_FILE + ".tmp"), "w") as f:
                json.dump(report, f, indent=2)
            os.replace(os.path.join(raw_dir, STATS_FILE + ".tmp"), os.path.join(raw_dir, STATS_FILE))
        offsets = os.path.join(new_dir, OFFSETS_FILE)
        if os.path.exists(offsets):
            shutil.copyfile(offsets, os.path.join(raw_dir, OFFSETS_FILE + ".tmp"))
            os.replace(os.path.join(raw_dir, OFFSETS_FILE + ".tmp"), os.path.join(raw_dir, OFFSETS_FILE))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"Merged: ratings {stats['ratings.csv']['rows']:,} | watches {stats['watches.csv']['rows']:,} "
          f"rows, window {summary['window_start']} .. {summary['window_end']} "
          f"(bound by {summary['bound_by']}; +{stats['watches.csv']['new_rows_added']:,} new watches, "
          f"{stats['watches.csv']['duplicates_dropped']:,} duplicates dropped)")
    return summary


def add_arguments(parser):
    parser.add_argument("--new", required=True, help="Staging dir written by `ingest --output`")
    parser.add_argument("--window-days", type=float, default=DEFAULT_WINDOW_DAYS)
    parser.add_argument("--max-watch-events", type=int, default=DEFAULT_MAX_WATCH_EVENTS)
    parser.add_argument("--no-prev", action="store_true", help="Do not keep <data>/raw.prev/")
    parser.add_argument("--compact-watches", action="store_true",
                        help="Fold per-minute watch rows into one row per (user, movie, hour)")


def run(args):
    return merge_raw(args.new, window_days=args.window_days, max_watch_events=args.max_watch_events,
                     keep_prev=not args.no_prev, compact=args.compact_watches)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Merge a staged ingest into the rolling raw data")
    add_arguments(parser)
    run(parser.parse_args(argv))
