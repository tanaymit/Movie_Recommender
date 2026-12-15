"""
Fetch step: user and movie metadata from the course API -> JSON lines.

    python -m pipeline fetch movies --from-data          # IDs seen in raw CSVs
    python -m pipeline fetch movies --ids the+shining+1980,pulp+fiction+1994
    python -m pipeline fetch users --from-data
    python -m pipeline fetch users --max-id 10000        # dense ID range

Output: <data>/raw/movies.jsonl, <data>/raw/users.jsonl (one record per line).

Three layers so the network is only in one of them:
- parse_movie / parse_user / records_from_payload: pure JSON -> record.
- ApiClient: one bulk GET (<= 200 comma-separated, URL-encoded IDs) with
  timeout, retry on timeouts, 429 and 5xx (honouring Retry-After, else
  exponential backoff). Takes any requests-like session.
- fetch_to_jsonl: batches IDs (splitting a batch that is not found), rate-limits,
  resumes from a previous output, and replaces the output atomically only if
  most batches succeeded.

Not asking for what cannot exist (M4 O3/O4). The Kafka stream carries injected
junk movie IDs: on 2026-11-30, 236,931 of 257,610 distinct movie IDs in the
7-day window were unknown (random strings like "AU0ItcbwV4ZtdJkKiG", typo'd
titles like "the+shawshank+reidemption+1994"). Each daily retrain asked the API
for all of them, splitting every not-found batch down to single IDs with no
pause: ~470k requests and ~3 h, which also starved the app's live profile
lookups (the daily ProfileAPIRateLimited alert). Now:
- movie IDs that cannot be a catalog slug (plausible_movie_id) are not requested;
- IDs the API answered "not found" are kept in <output>.not_found for
  NOT_FOUND_TTL_DAYS and not requested again (--refresh ignores the list);
- the requests that split a not-found batch are paced (split_pause_s).
"""

import argparse
import json
import os
import re
import time
from collections import Counter
from urllib.parse import quote

import pandas as pd

from pipeline import config
from pipeline.validation import valid_movie_id, valid_user_id

BATCH_SIZE = 200          # API limit for bulk requests
RETRY_STATUS = {429, 500, 502, 503, 504}
NOT_FOUND_TTL_DAYS = 30   # a catalog movie/user that appears later is asked again after this
SPLIT_PAUSE_S = 0.1       # between the requests that split a not-found batch (<= 10 req/s)

# Every catalog slug is lowercase and has a "+" (words, then the year): all 20,732
# known movies on 2026-11-30 match, while 218,900 of the 236,931 unknown IDs (random
# strings) do not. Typo'd titles still match; the not-found list handles those.
PLAUSIBLE_MOVIE_ID = re.compile(r"[^A-Z\s]*\+[^A-Z\s]*")


def plausible_movie_id(movie_id):
    return bool(PLAUSIBLE_MOVIE_ID.fullmatch(movie_id))


# ------------------------------------------------------------- pure parsing

def parse_movie(obj):
    from pipeline.validation import movie_record
    record, errors = movie_record(obj)
    if errors:
        import logging
        logging.getLogger(__name__).warning("Movie schema: %s", ",".join(errors))
    return record


def parse_user(obj):
    from pipeline.validation import user_record
    record, errors = user_record(obj)
    if errors:
        import logging
        logging.getLogger(__name__).warning("User schema: %s", ",".join(errors))
    return record


PARSERS = {"movie": parse_movie, "user": parse_user}


def records_from_payload(payload, kind):
    """A bulk response is a list, a single lookup a dict; keep the parseable ones."""
    items = payload if isinstance(payload, list) else [payload]
    parse = PARSERS[kind]
    return [r for r in (parse(item) for item in items) if r is not None]


# ------------------------------------------------------------------- client

class FetchFailed(RuntimeError):
    """Too many batches failed; the previous output file was left in place."""


class ApiClient:
    """Thin HTTP client for <api>/movie/<ids> and <api>/user/<ids>."""

    def __init__(self, base_url=None, session=None, timeout=30, retries=3,
                 backoff_s=1.0, max_retry_after_s=60, sleep=time.sleep):
        if session is None:
            import requests
            session = requests.Session()
        self.base_url = (base_url or config.api_url()).rstrip("/")
        self.session = session
        self.timeout = timeout
        self.retries = retries
        self.backoff_s = backoff_s
        self.max_retry_after_s = max_retry_after_s
        self.sleep = sleep

    def url(self, kind, ids):
        # Each ID is percent-encoded (a '/', '?', '#' or ',' inside an ID would
        # otherwise change the request); '+' is part of movie slugs and kept.
        return f"{self.base_url}/{kind}/" + ",".join(quote(str(i), safe="+") for i in ids)

    def _wait(self, resp, attempt):
        """Seconds to wait before the next try: Retry-After if the server sent one."""
        headers = getattr(resp, "headers", None) or {}
        retry_after = headers.get("Retry-After")
        if retry_after is not None:
            try:
                return min(max(float(retry_after), 0.0), self.max_retry_after_s)
            except ValueError:
                pass  # HTTP-date form: fall back to backoff
        return self.backoff_s * 2 ** attempt

    @staticmethod
    def _is_not_found(resp):
        """404, or a 400/404 whose JSON {"message": "... not found"} says an ID is unknown."""
        if resp.status_code not in (400, 404):
            return False
        if resp.status_code == 404:
            return True
        try:
            body = resp.json()
        except Exception:
            return False
        message = body.get("message") if isinstance(body, dict) else None
        return isinstance(message, str) and "not found" in message.lower()

    def request(self, kind, ids):
        """
        GET one batch -> (status, payload). status is "ok", "not_found" (404, or
        400 with a "not found" message; a bulk call fails if any one ID is unknown)
        or "failed" (retries exhausted or non-retryable error). Never raises.
        """
        error = None
        for attempt in range(self.retries + 1):
            resp = None
            try:
                resp = self.session.get(self.url(kind, ids), timeout=self.timeout)
            except Exception as exc:  # timeouts, connection resets
                error = repr(exc)
            else:
                if resp.status_code == 200:
                    try:
                        return "ok", resp.json()
                    except ValueError:
                        return "failed", None
                if self._is_not_found(resp):
                    return "not_found", None
                if resp.status_code not in RETRY_STATUS:
                    return "failed", None
                error = f"HTTP {resp.status_code}"
            if attempt < self.retries:
                self.sleep(self._wait(resp, attempt))
        print(f"  WARN: giving up on {kind} batch of {len(ids)} ({error})")
        return "failed", None

    def get(self, kind, ids):
        """Decoded JSON for one batch, or None on any failure."""
        status, payload = self.request(kind, ids)
        return payload if status == "ok" else None


def fetch_batch(client, kind, ids, stats, not_found_ids=None, split_pause_s=0.0):
    """
    Records for one batch. A bulk not-found (one unknown ID can fail all 200) is
    retried in halves down to single IDs, so only the unknown ones are lost.
    Unknown IDs are appended to not_found_ids; each split request waits
    split_pause_s first, so a batch of junk IDs is not a burst of 2n requests.
    """
    status, payload = client.request(kind, ids)
    if status == "ok":
        records = records_from_payload(payload, kind)
        stats["rejected"] += (len(payload) if isinstance(payload, list) else 1) - len(records)
        return records
    if status == "not_found":
        if len(ids) == 1:
            stats["not_found"] += 1
            if not_found_ids is not None:
                not_found_ids.append(ids[0])
            return []
        mid = len(ids) // 2
        out = []
        for half in (ids[:mid], ids[mid:]):
            if split_pause_s:
                client.sleep(split_pause_s)
            stats["split_requests"] += 1
            out += fetch_batch(client, kind, half, stats, not_found_ids, split_pause_s)
        return out
    stats["failed_batches"] += 1
    return []


def batches(ids, size=BATCH_SIZE):
    ids = list(ids)
    for i in range(0, len(ids), size):
        yield ids[i:i + size]


ID_FIELD = {"movie": "id", "user": "user_id"}


def existing_records(path, kind):
    """(records, ids) already in a previous output file; unreadable lines are skipped."""
    records, ids = [], set()
    if not os.path.exists(path):
        return records, ids
    with open(path) as f:
        for line in f:
            try:
                rec = PARSERS[kind](json.loads(line))
            except ValueError:
                continue
            if rec is not None:
                records.append(rec)
                ids.add(str(rec[ID_FIELD[kind]]))
    return records, ids


def not_found_path(out_path):
    return out_path + ".not_found"


def load_not_found(path, now=None, ttl_days=NOT_FOUND_TTL_DAYS):
    """{id: first_seen_epoch} from a not-found list, dropping entries older than ttl_days."""
    now = time.time() if now is None else now
    keep = {}
    if not os.path.exists(path):
        return keep
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            try:
                seen = float(parts[1])
            except ValueError:
                continue
            if now - seen <= ttl_days * 86400:
                keep[parts[0]] = seen
    return keep


def save_not_found(path, entries):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for i, seen in sorted(entries.items()):
            f.write(f"{i}\t{seen:.0f}\n")
    os.replace(tmp, path)


def fetch_to_jsonl(kind, ids, out_path, client=None, batch_size=BATCH_SIZE, pause_s=0.5,
                   resume=True, max_failed_fraction=0.5, split_pause_s=SPLIT_PAUSE_S,
                   now=None):
    """
    Fetch IDs in batches into out_path (one JSON record per line). Returns stats.

    - resume: IDs already in out_path are kept and not requested again, so an
      interrupted run continues where it stopped; IDs on the not-found list
      (<out_path>.not_found, younger than NOT_FOUND_TTL_DAYS) are not requested
      either. resume=False (--refresh) asks for everything again.
    - movie IDs that cannot be catalog slugs are skipped (implausible_ids).
    - Output goes to out_path.tmp and replaces out_path only if at most
      max_failed_fraction of the batches failed; otherwise FetchFailed is
      raised and the previous file is untouched.
    """
    client = client or ApiClient()
    ids = [str(i) for i in ids]
    stats = Counter()
    is_valid = valid_movie_id if kind == "movie" else valid_user_id
    valid = [i for i in ids if is_valid(i)]
    stats["invalid_ids"] = len(ids) - len(valid)
    ids = valid
    if kind == "movie":
        plausible = [i for i in ids if plausible_movie_id(i)]
        stats["implausible_ids"] = len(ids) - len(plausible)
        ids = plausible
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    kept, present = existing_records(out_path, kind) if resume else ([], set())
    todo = [i for i in ids if i not in present]
    stats["skipped_existing"] = len(ids) - len(todo)
    nf_path = not_found_path(out_path)
    now = time.time() if now is None else now
    known_missing = load_not_found(nf_path, now=now)
    if resume:
        before = len(todo)
        todo = [i for i in todo if i not in known_missing]
        stats["skipped_not_found"] = before - len(todo)
    print(f"Fetching {len(todo):,} {kind}s ({stats['skipped_existing']:,} already in "
          f"{out_path}, {stats['skipped_not_found']:,} known not found, "
          f"{stats['implausible_ids']:,} implausible) in batches of {batch_size}")
    new_missing = []

    tmp = out_path + ".tmp"
    start = time.time()
    try:
        with open(tmp, "w") as out:
            for rec in kept:
                out.write(json.dumps(rec) + "\n")
            for n, batch in enumerate(batches(todo, batch_size), 1):
                stats["batches"] += 1
                for rec in fetch_batch(client, kind, batch, stats, new_missing, split_pause_s):
                    out.write(json.dumps(rec) + "\n")
                    stats["records"] += 1
                if n % 50 == 0:
                    print(f"  {n * batch_size:,}/{len(todo):,} | records {stats['records']:,} | "
                          f"failed batches {stats['failed_batches']} | {time.time() - start:.0f}s")
                if pause_s:
                    client.sleep(pause_s)
        # Kept even if the run fails below: the API did answer "not found" for these.
        save_not_found(nf_path, {**known_missing, **{i: now for i in new_missing}})
        if stats["batches"] and stats["failed_batches"] > max_failed_fraction * stats["batches"]:
            raise FetchFailed(f"{stats['failed_batches']} of {stats['batches']} batches failed; "
                              f"kept the previous {out_path}")
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    stats["fetched"] = stats["records"]
    print(f"Done: fetched={stats['fetched']:,} not_found={stats['not_found']} "
          f"invalid_ids={stats['invalid_ids']} failed_batches={stats['failed_batches']} "
          f"({stats['rejected']} rejected) requests={stats['batches'] + stats['split_requests']:,} "
          f"in {time.time() - start:.0f}s")
    return stats


def ids_from_raw(column, raw_dir=None):
    """Unique values of user_id or movie_id across raw ratings.csv / watches.csv."""
    raw_dir = raw_dir or config.raw_dir()
    ids = set()
    for name in ("ratings.csv", "watches.csv"):
        path = os.path.join(raw_dir, name)
        if os.path.exists(path):
            ids.update(pd.read_csv(path, usecols=[column], dtype=str)[column].dropna())
    if not ids:
        raise SystemExit(f"No {column}s found in {raw_dir}. Run `python -m pipeline ingest` first.")
    if column == "user_id":
        return sorted(ids, key=int)
    return sorted(ids)


# ---------------------------------------------------------------------- CLI

def add_arguments(parser):
    parser.add_argument("kind", choices=["movies", "users"])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-data", action="store_true",
                     help="IDs observed in raw ratings.csv / watches.csv")
    src.add_argument("--ids", help="Comma-separated IDs")
    src.add_argument("--max-id", type=int, help="Users only: fetch IDs 1..max-id")
    parser.add_argument("--pause", type=float, default=0.5, help="Seconds between batches")
    parser.add_argument("--output", default=None, help="Default: <data>/raw/<kind>.jsonl")
    parser.add_argument("--refresh", action="store_true",
                        help="Re-fetch IDs already in the output file (default: skip them)")


def run(args):
    kind = args.kind[:-1]  # movies -> movie
    if args.from_data:
        ids = ids_from_raw(f"{kind}_id")
    elif args.ids:
        ids = [i for i in args.ids.split(",") if i]
    elif kind == "user":
        ids = [str(i) for i in range(1, args.max_id + 1)]
    else:
        raise SystemExit("--max-id only applies to users")
    out = args.output or config.raw_path(f"{args.kind}.jsonl")
    return fetch_to_jsonl(kind, ids, out, pause_s=args.pause, resume=not args.refresh)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch user/movie metadata from the course API")
    add_arguments(parser)
    run(parser.parse_args(argv))
