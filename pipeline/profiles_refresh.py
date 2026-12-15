"""
Profiles-refresh step: keep the cold-start profile SQLite current without a
redeploy. Meant to run once a day off-peak (scripts/refresh_profiles.sh,
installed by deploy/install_profile_refresh.sh).

    python -m pipeline profiles-refresh [--dir DIR] [--container NAME]
        [--bootstrap-from USERS.JSONL] [--max-requests N] [--max-seconds S]
        [--max-rps R] [--since 26h] [--ids-file FILE] [--dry-run]
        [--sweep|--no-sweep] [--sweep-only] [--sweep-max-requests N]
        [--sweep-max-seconds S] [--sweep-max-id N]

What a run does, in <DIR> (default $TEAM24_PROFILES_DIR or <data>/profiles):
  1. takes a lock (flock on .refresh.lock); a second run exits with code 3;
  2. collects the user IDs the app served (`User: <id> |` lines of
     `docker logs --since 26h <container>`, plus --ids-file), keeps the valid
     ones, and drops those already in profiles.sqlite or users.jsonl, and
     those the API called unknown in the last 7 days (not_found.json);
  3. fetches the rest with pipeline.fetch's bulk client, 200 IDs per request
     (a bulk 400 "user not found" is split in halves), paced at --max-rps,
     appending every record to users.jsonl as it arrives; it STOPS, keeping
     what it has, on the first HTTP 429, after --max-requests API requests
     (3000) or --max-seconds (45 min);
  4. if anything arrived, rebuilds profiles.sqlite next to the old one
     (`profiles-db`), checks it (no fewer rows than before, lookups work),
     keeps the old file as profiles.sqlite.prev and renames the new one into
     place. serving re-checks the file every 60 s and swaps without restart;
  5. unless --no-sweep (env PROFILES_SWEEP=0), continues with the resumable
     full-ID sweep (pipeline/profile_sweep.py) on its own request and runtime
     budget, before the single rebuild in step 4;
  6. appends one JSON line to refresh.log (a "sweep" object when it ran).
Any failure leaves the live profiles.sqlite untouched and exits non-zero.
With no DB yet, --bootstrap-from seeds users.jsonl (copied, the source is
not modified) and builds the first DB.
"""

import argparse
import fcntl
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time

from pipeline import config, fetch, profile_sweep
from pipeline.profiles_db import build_profiles_db
from pipeline.validation import valid_user_id

NOT_FOUND_TTL = 7 * 24 * 3600
USER_LINE = re.compile(r"\bUser: (\S+) \|")
EXIT_LOCKED = 3


class RateLimited(Exception):
    """The API answered HTTP 429."""


class RefreshFailed(RuntimeError):
    """The new database did not pass its checks; the live one was not touched."""


def default_dir():
    return os.environ.get("TEAM24_PROFILES_DIR") or os.path.join(config.data_dir(), "profiles")


# ---------------------------------------------------------------- id sources

def read_container_logs(container, since="26h"):
    """Text of `docker logs --since`, via docker or `sg docker` (group not yet active)."""
    for cmd in (["docker", "logs", "--since", since, container],
                ["sg", "docker", "-c", f"docker logs --since {since} {container}"]):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300)
        except (OSError, subprocess.SubprocessError):
            continue
        if res.returncode == 0:
            return res.stdout + res.stderr
    raise RefreshFailed(f"cannot read the logs of container {container}")


def ids_from_logs(text):
    """Unique valid user IDs in order of first appearance."""
    seen = {}
    for match in USER_LINE.finditer(text):
        uid = match.group(1)
        if valid_user_id(uid):
            seen.setdefault(uid, None)
    return list(seen)


def ids_from_file(path):
    with open(path) as f:
        return [u for u in (line.strip() for line in f) if valid_user_id(u)]


def db_ids(path):
    if not os.path.isfile(path):
        return set()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return {r[0] for r in conn.execute("SELECT user_id FROM profiles")}
    finally:
        conn.close()


def store_ids(path):
    ids = set()
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    ids.add(str(json.loads(line).get("user_id")))
                except (ValueError, AttributeError):
                    continue
    return ids


# ------------------------------------------------------------ not-found ledger

def load_ledger(path, now, ttl=NOT_FOUND_TTL):
    try:
        with open(path) as f:
            raw = json.load(f)
        return {str(k): float(v) for k, v in raw.items() if now - float(v) < ttl}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def save_ledger(path, ledger):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(ledger, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------------- fetch

class PoliteClient(fetch.ApiClient):
    """ApiClient that paces its requests, counts them, and gives up on a 429."""

    def __init__(self, *args, max_rps=2.0, clock=time.monotonic, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_interval = 1.0 / max_rps if max_rps > 0 else 0.0
        self.clock, self.requests, self._last = clock, 0, None
        inner = self.session

        class Paced:
            def get(paced, url, timeout=None):   # noqa: N805
                if self._last is not None:
                    wait = self._last + self.min_interval - self.clock()
                    if wait > 0:
                        self.sleep(wait)
                self._last = self.clock()
                self.requests += 1
                return inner.get(url, timeout=timeout)

        self.session = Paced()

    def _wait(self, resp, attempt):
        if getattr(resp, "status_code", None) == 429:
            raise RateLimited()
        return super()._wait(resp, attempt)

    def request(self, kind, ids):
        try:
            return super().request(kind, ids)
        except RateLimited:
            return "rate_limited", None


def fetch_missing(client, ids, on_records, limits, clock=time.monotonic):
    """
    Fetch `ids` in bulk requests, splitting a "not found" batch in halves.
    on_records(list) gets each batch of parsed records. Returns
    (stats, stopped_reason) with reason one of done, 429, budget, runtime.
    """
    stats = {"fetched": 0, "not_found": [], "unavailable": [], "failed": 0, "rejected": 0}
    started = clock()
    work = [ids[i:i + fetch.BATCH_SIZE] for i in range(0, len(ids), fetch.BATCH_SIZE)]
    work.reverse()
    while work:
        if client.requests >= limits["max_requests"]:
            return stats, "budget"
        if clock() - started >= limits["max_seconds"]:
            return stats, "runtime"
        batch = work.pop()
        status, payload = client.request("user", batch)
        if status == "rate_limited":
            return stats, "429"
        if status == "ok":
            records = fetch.records_from_payload(payload, "user")
            stats["rejected"] += (len(payload) if isinstance(payload, list) else 1) - len(records)
            if records:
                on_records(records)
            stats["fetched"] += len(records)
            got = {str(r["user_id"]) for r in records}
            # Answered 200 but unusable (omitted or rejected by validation):
            # don't ask again tomorrow.
            stats["unavailable"] += [i for i in batch if i not in got]
        elif status == "not_found":
            if len(batch) == 1:
                stats["not_found"].append(batch[0])
            else:
                mid = len(batch) // 2
                work.append(batch[mid:])
                work.append(batch[:mid])
        else:
            stats["failed"] += 1
    return stats, "done"


# -------------------------------------------------------------------- rebuild

def count_rows(path):
    conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        return conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
    finally:
        conn.close()


def rebuild(store, db_path, rows_before, sample):
    """
    Build a new DB from the store beside db_path, check it, keep the old one
    as <db>.prev and rename the new one into place. Returns the new row count.
    """
    tmp = f"{db_path}.new-{os.getpid()}"
    try:
        build_profiles_db(store, tmp)
        rows = count_rows(tmp)
        if rows < rows_before:
            raise RefreshFailed(f"new DB has {rows} rows, fewer than the {rows_before} before")
        conn = sqlite3.connect(f"file:{tmp}?mode=ro&immutable=1", uri=True)
        try:
            for uid in sample:
                if conn.execute("SELECT 1 FROM profiles WHERE user_id = ?", (uid,)).fetchone() is None:
                    raise RefreshFailed(f"sample lookup of user {uid} failed in the new DB")
        finally:
            conn.close()
        os.chmod(tmp, 0o644)
        if os.path.exists(db_path):
            prev = db_path + ".prev"
            if os.path.lexists(prev):
                os.remove(prev)
            os.link(db_path, prev)   # Same inode: the old file, kept without a copy.
        os.replace(tmp, db_path)
        return rows
    finally:
        if os.path.lexists(tmp):
            os.remove(tmp)


def append_records(path, records):
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def log_summary(directory, summary):
    with open(os.path.join(directory, "refresh.log"), "a") as f:
        f.write(json.dumps(summary, separators=(",", ":")) + "\n")


# ------------------------------------------------------------------------ run

def refresh(directory, container="team24-rec-8082", bootstrap_from=None, since="26h",
            ids_file=None, max_requests=3000, max_seconds=45 * 60, max_rps=2.0,
            dry_run=False, sweep=False, sweep_only=False, sweep_max_requests=2500,
            sweep_max_seconds=30 * 60, sweep_max_id=profile_sweep.DEFAULT_MAX_ID, client=None, read_logs=read_container_logs, clock=time.monotonic,
            now=time.time):
    """One refresh run; returns the summary dict. Raises RefreshFailed / OSError on failure."""
    os.makedirs(directory, exist_ok=True)
    os.chmod(directory, 0o755)   # The container (uid 10001) reads the DB through a mount.
    lock = open(os.path.join(directory, ".refresh.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        print(f"profiles-refresh: another run holds {directory}/.refresh.lock", file=sys.stderr)
        raise SystemExit(EXIT_LOCKED) from None
    started = clock()
    db_path = os.path.join(directory, "profiles.sqlite")
    store = os.path.join(directory, "users.jsonl")
    summary = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now())), "dir": directory}
    try:
        bootstrapped = False
        if not os.path.exists(store):
            if not bootstrap_from:
                raise RefreshFailed(f"no {store}; pass --bootstrap-from USERS.JSONL to seed it")
            tmp = f"{store}.tmp-{os.getpid()}"
            shutil.copyfile(bootstrap_from, tmp)
            os.replace(tmp, store)
            bootstrapped = True
        rows_before = 0
        if os.path.isfile(db_path):
            rows_before = count_rows(db_path)
        elif not dry_run:
            rows_before = rebuild(store, db_path, 0, [])   # First DB, from the seeded store.
            bootstrapped = True
        have = db_ids(db_path) | store_ids(store)
        ledger = load_ledger(os.path.join(directory, "not_found.json"), now())
        sweep_ledger = load_ledger(os.path.join(directory, profile_sweep.LEDGER_FILE), now(),
                                   ttl=profile_sweep.SWEEP_TTL)
        seen = ids_from_logs(read_logs(container, since)) if container and not sweep_only else []
        if ids_file:
            seen = list(dict.fromkeys(seen + ids_from_file(ids_file)))
        missing = [u for u in seen if u not in have and u not in ledger and u not in sweep_ledger]
        summary.update(ids_seen=len(seen), missing=len(missing), requests=0, fetched=0,
                       not_found=0, failed=0, stopped_reason="done", bootstrapped=bootstrapped,
                       rows_before=rows_before, rows_after=rows_before)
        if dry_run:
            summary["stopped_reason"] = "dry_run"
            return summary
        fetched_ids = []

        def keep(records):
            append_records(store, records)
            fetched_ids.extend(str(r["user_id"]) for r in records)

        try:
            if missing:
                client = client or PoliteClient(max_rps=max_rps, retries=2)
                stats, reason = fetch_missing(client, missing, keep,
                                              {"max_requests": max_requests, "max_seconds": max_seconds},
                                              clock=clock)
                for uid in stats["not_found"] + stats["unavailable"]:
                    ledger[uid] = now()
                save_ledger(os.path.join(directory, "not_found.json"), ledger)
                have.update(fetched_ids)
                summary.update(requests=client.requests, fetched=stats["fetched"],
                               not_found=len(stats["not_found"]) + len(stats["unavailable"]),
                               failed=stats["failed"], stopped_reason=reason)
            if sweep or sweep_only:
                if summary["stopped_reason"] == "429":
                    summary["sweep"] = {"stopped_reason": "skipped_429"}   # Still rate limited.
                else:
                    client = client or PoliteClient(max_rps=max_rps, retries=2)
                    known = [int(u) for u in have if valid_user_id(u)] + [int(u) for u in seen if valid_user_id(u)]
                    summary["sweep"] = profile_sweep.sweep(
                        directory, client, have, keep, max(known, default=0),
                        max_requests=sweep_max_requests, max_seconds=sweep_max_seconds,
                        max_id=sweep_max_id, clock=clock, now=now)
        finally:
            # Whatever arrived (even if the sweep failed half way) goes into the DB.
            if fetched_ids:
                sample = fetched_ids[:10] + fetched_ids[-10:]
                summary["rows_after"] = rebuild(store, db_path, rows_before, sample)
        return summary
    except BaseException as exc:
        summary.update(error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary["duration_s"] = round(clock() - started, 1)
        if "dir" in summary and (summary.get("error") or not dry_run):
            try:
                log_summary(directory, summary)
            except OSError:
                pass
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def add_arguments(parser):
    parser.add_argument("--dir", default=None, help="Profiles directory (default $TEAM24_PROFILES_DIR or <data>/profiles)")
    parser.add_argument("--container", default="team24-rec-8082", help="App container whose logs list served users ('' = none)")
    parser.add_argument("--since", default="26h", help="docker logs --since window")
    parser.add_argument("--ids-file", default=None, help="Extra user IDs, one per line")
    parser.add_argument("--bootstrap-from", default=None, help="users.jsonl to seed an empty directory (copied)")
    parser.add_argument("--max-requests", type=int, default=3000, help="Stop after this many API requests")
    parser.add_argument("--max-seconds", type=float, default=45 * 60, help="Stop after this much run time")
    parser.add_argument("--max-rps", type=float, default=2.0, help="API requests per second")
    env_on = os.environ.get("PROFILES_SWEEP", "1").lower() not in ("0", "false", "no", "off", "")
    parser.add_argument("--sweep", action=argparse.BooleanOptionalAction, default=env_on,
                        help="After the served-ids pass, sweep ids 1..upper for missing profiles "
                             "(default on; env PROFILES_SWEEP=0 turns it off)")
    parser.add_argument("--sweep-only", action="store_true", help="Only the sweep, skip the served-ids pass")
    parser.add_argument("--sweep-max-requests", type=int,
                        default=int(os.environ.get("SWEEP_MAX_REQUESTS", 2500)),
                        help="Separate API request budget of the sweep")
    parser.add_argument("--sweep-max-seconds", type=float, default=30 * 60, help="Separate run-time limit of the sweep")
    parser.add_argument("--sweep-max-id", type=int,
                        default=int(os.environ.get("SWEEP_MAX_ID", profile_sweep.DEFAULT_MAX_ID)),
                        help="Highest id the sweep visits (env SWEEP_MAX_ID)")
    parser.add_argument("--dry-run", action="store_true", help="Count what is missing; fetch and write nothing")


def run(args):
    directory = args.dir or default_dir()
    try:
        summary = refresh(directory, container=args.container, bootstrap_from=args.bootstrap_from,
                          since=args.since, ids_file=args.ids_file, max_requests=args.max_requests,
                          max_seconds=args.max_seconds, max_rps=args.max_rps, dry_run=args.dry_run,
                          sweep=args.sweep, sweep_only=args.sweep_only,
                          sweep_max_requests=args.sweep_max_requests,
                          sweep_max_seconds=args.sweep_max_seconds, sweep_max_id=args.sweep_max_id)
    except RefreshFailed as exc:
        print(f"profiles-refresh FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps(summary, separators=(",", ":")))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Refresh the cold-start profile SQLite")
    add_arguments(parser)
    run(parser.parse_args(argv))
