"""Profile lookup with caching, shared fetches, and a request timeout."""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import http.client
import json
import logging
import os
import socket
import sqlite3
import threading
import time
import weakref
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

from models.cold_start import description
from serving.metrics import record_profile_db, record_profile_fetch, record_profile_lookup
from pipeline.validation import user_record

# Self-descriptions are short prose; capping what we cache bounds memory
# (50,000 cached profiles x 2 fields x 2 KB = 200 MB worst case per worker).
MAX_DESCRIPTION_CHARS = 2048


def valid_uid(uid):
    return uid.isascii() and uid.isdigit() and len(uid) <= 20


def clean_profile(uid, value):
    if not isinstance(value, dict) or str(value.get("user_id")) != str(uid):
        return None
    value, errors = user_record(value)
    if value is None:
        return None
    if errors:
        import logging
        logging.getLogger(__name__).warning("Profile schema: %s", ",".join(errors))
    return {"user_id": str(uid),
            "self_description_likes": description(value, "self_description_likes")[:MAX_DESCRIPTION_CHARS],
            "self_description_dislikes": description(value, "self_description_dislikes")[:MAX_DESCRIPTION_CHARS]}


class FetchTimeout(Exception):
    """The whole fetch (connect + headers + body) exceeded its deadline."""


class ProfileAPIError(Exception):
    """The profile API answered with a non-200 status other than 404 or a 400 "not found" (429, 5xx, ...)."""

    def __init__(self, status, retry_after=None):
        super().__init__(f"profile API returned HTTP {status}")
        self.status = status
        self.retry_after = retry_after


# 429 is deliberately absent: an immediate retry only adds load to a service
# that just asked us to slow down. ProfileStore backs off instead (Cooldown).
RETRY_STATUSES = (502, 503, 504)
RETRY_BACKOFF = 0.05      # Seconds to wait before the single retry, absent Retry-After.
MIN_RETRY_BUDGET = 0.15   # A retry needs at least this much deadline left after the wait.


MAX_ERROR_BODY_BYTES = 4096   # Bound on reading a 400 body to look for "not found".


def _says_not_found(body):
    """True if `body` is JSON like {"message": "... not found"} (same rule as pipeline/fetch.py)."""
    try:
        message = json.loads(body).get("message")
    except (ValueError, AttributeError):
        return False
    return isinstance(message, str) and "not found" in message.lower()


def _retry_after(value):
    """Numeric Retry-After in seconds, or None (HTTP-date form is ignored)."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if 0 <= seconds < 3600 else None


DEFAULT_TTL = 24 * 3600   # Self-descriptions don't change; serving/config.py: PROFILE_TTL_SECONDS.


class ErrorLog:
    """At most one WARNING per `interval` seconds, summarising errors by status (no user ids)."""

    def __init__(self, interval=30.0):
        self.interval, self.counts, self.last, self.lock = interval, {}, None, threading.Lock()
        self.notes = set()

    def note(self, text):
        """Attach a short note (e.g. a cooldown) to the next report."""
        with self.lock:
            self.notes.add(text)

    def record(self, status):
        now = time.monotonic()
        with self.lock:
            self.counts[status] = self.counts.get(status, 0) + 1
            if self.last is not None and now - self.last < self.interval:
                return
            counts, self.counts, self.last = self.counts, {}, now
            notes, self.notes = sorted(self.notes), set()
        import logging
        logging.getLogger(__name__).warning(
            "Profile API errors since last report: %s%s",
            ", ".join(f"HTTP {k}={v}" for k, v in sorted(counts.items())),
            f" ({'; '.join(notes)})" if notes else "")


def http_fetcher(base_url, deadline=0.5, connect_timeout=0.15, max_bytes=65536):
    """
    Fetch numeric user IDs from the configured profile API.

    `deadline` is a wall-clock bound on the whole fetch. Per-socket timeouts
    alone don't bound it: a server that drips one byte every 100 ms never
    trips a 200 ms read timeout, and held a fetch worker for 51 s. A timer
    shuts the socket down at the deadline, which unblocks any pending read.
    """
    parts = urlsplit(base_url.rstrip("/"))
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"Unsupported profile API URL: {base_url!r}")
    connection_class = (http.client.HTTPSConnection if parts.scheme == "https"
                        else http.client.HTTPConnection)
    prefix = parts.path

    def attempt(uid, budget):
        """One request bounded by `budget` seconds. Returns (status, profile, retry_after)."""
        started = time.monotonic()
        conn = connection_class(parts.hostname, parts.port, timeout=min(connect_timeout, budget))
        expired = threading.Event()
        # http.client drops conn.sock once the response owns the socket
        # (Connection: close), so keep our own reference for abort().
        held = []

        def abort():
            expired.set()
            for sock in list(held):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        timer = threading.Timer(budget, abort)
        timer.daemon = True
        timer.start()
        try:
            conn.request("GET", f"{prefix}/user/{uid}",
                         headers={"Accept": "application/json", "Connection": "close"})
            held.append(conn.sock)
            if expired.is_set():
                raise FetchTimeout(uid)
            conn.sock.settimeout(max(0.01, budget - (time.monotonic() - started)))
            response = conn.getresponse()
            if response.status == 404:
                return 404, None, None
            if response.status == 400:
                # The course API answers 400 {"message": "user not found"} for unknown users.
                body = response.read(MAX_ERROR_BODY_BYTES)
                if expired.is_set():
                    raise FetchTimeout(uid)
                if _says_not_found(body):
                    return 404, None, None
                return 400, None, None
            if response.status != 200:
                return response.status, None, _retry_after(response.getheader("Retry-After"))
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                return 200, None, None
            if expired.is_set():
                raise FetchTimeout(uid)
            return 200, clean_profile(uid, json.loads(body)), None
        except (OSError, http.client.HTTPException, ValueError):
            if expired.is_set() or time.monotonic() - started >= budget:
                raise FetchTimeout(uid) from None
            raise
        finally:
            timer.cancel()
            conn.close()

    def fetch(uid):
        if not valid_uid(uid):
            return None
        started = time.monotonic()
        for tries in (0, 1):
            status, profile, retry_after = attempt(uid, deadline - (time.monotonic() - started))
            if status == 200 or status == 404:
                return profile
            if tries == 0 and status in RETRY_STATUSES:
                wait = RETRY_BACKOFF if retry_after is None else retry_after
                remaining = deadline - (time.monotonic() - started) - wait
                # Retry-After that doesn't fit the deadline means no retry at all.
                if remaining >= MIN_RETRY_BUDGET:
                    time.sleep(wait)
                    continue
            raise ProfileAPIError(status, retry_after)

    return fetch


class Cooldown:
    """
    Per-process pause in API calls after an HTTP 429. It lasts the numeric
    Retry-After (at most MAX_RETRY_AFTER seconds), else an exponential
    backoff of 1 s, 2 s, ... up to 30 s; a successful call resets the backoff.
    """
    MIN_BACKOFF, MAX_BACKOFF, MAX_RETRY_AFTER = 1.0, 30.0, 60.0

    def __init__(self, clock=time.monotonic):
        self.clock, self.until, self.backoff = clock, 0.0, 0.0
        self.lock = threading.Lock()

    def active(self):
        return self.clock() < self.until

    def trip(self, retry_after=None):
        """Start (or extend) the cooldown; returns its length in seconds."""
        with self.lock:
            if retry_after is not None and retry_after <= self.MAX_RETRY_AFTER:
                length = retry_after
            else:
                self.backoff = min(self.backoff * 2, self.MAX_BACKOFF) if self.backoff \
                    else self.MIN_BACKOFF
                length = self.backoff
            self.until = max(self.until, self.clock() + length)
            return length

    def reset(self):
        with self.lock:
            self.backoff = 0.0


_live_dbs = weakref.WeakSet()


def _reset_dbs_in_child():
    for db in list(_live_dbs):
        db._after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_dbs_in_child)


class ProfileDB:
    """
    Read-only SQLite file of preloaded profiles (built by `python -m pipeline
    profiles-db`). Nothing is loaded into Python memory: lookups are primary
    key reads that SQLite serves from its page cache / the OS page cache.

    Hot reload. At most every `recheck` seconds (60) one lookup stats the
    file (inode, mtime, size). If it changed, that lookup opens the new file,
    checks it, and swaps it in under the lock; the other lookups carry on with
    the old connection meanwhile, so a request never waits on more than one
    stat per minute plus, once per refresh, the open of the new file. The
    file is opened `immutable=1`, which is only safe because the writer
    (pipeline/profiles_refresh.py) replaces the file by rename: a connection
    that is already open keeps the old inode and sees a consistent file.
    A new file that fails to open or check is logged and ignored (the old
    one keeps serving); a file that disappears is ignored the same way.

    The connection is opened lazily and dropped (not closed) in a forked
    child: gunicorn preloads the app in the master, and a SQLite connection
    must not cross fork. Each process polls on its own.
    """
    RECHECK_SECONDS = 60.0

    def __init__(self, path, recheck=RECHECK_SECONDS, clock=time.monotonic, stat=os.stat):
        self.path, self.recheck, self.clock, self.stat = path, recheck, clock, stat
        self.lock = threading.Lock()
        self.pid = None
        self._reset()
        _live_dbs.add(self)

    def _reset(self):
        self.conn, self.sig, self.rows, self.mtime = None, None, None, None
        self.next_check, self.checking = 0.0, False
        self.has_age = True   # False for a file built before the age column existed

    def _after_fork(self):
        self.lock = threading.Lock()   # A thread of the parent may have held it.
        self._reset()
        self.pid = os.getpid()

    def _connect(self):
        uri = "file:" + quote(os.path.abspath(self.path)) + "?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, check_same_thread=False)

    def _check_pid(self):
        if self.pid != os.getpid():   # Drop, don't close, the parent's connection.
            self._after_fork()

    def poll(self):
        """Re-stat the file if `recheck` seconds passed; swap in a changed file."""
        with self.lock:
            self._check_pid()
            now = self.clock()
            if now < self.next_check or self.checking:
                return
            self.next_check = now + self.recheck
            self.checking, seen = True, self.sig
        try:
            try:
                st = self.stat(self.path)
            except OSError:
                return   # Missing for now: keep what we have.
            sig = (st.st_ino, st.st_mtime_ns, st.st_size)
            if sig == seen:
                return
            conn, rows, error = None, None, None
            try:
                conn = self._connect()
                rows = conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
            except sqlite3.Error as exc:
                error = exc
                if conn is not None:
                    conn.close()
                conn = None
            with self.lock:
                if self.pid != os.getpid():
                    return
                self.sig = sig   # Also after a failure: retry only when the file changes again.
                if conn is None:
                    logging.getLogger(__name__).warning(
                        "Profile DB %s unusable (%s); %s", self.path, error,
                        "keeping the previous file" if self.conn is not None else "using the API only")
                    return
                old, self.conn, self.rows, self.mtime = self.conn, conn, rows, st.st_mtime
                self.has_age = True
                if old is not None:
                    old.close()
            record_profile_db(rows, st.st_mtime)
            logging.getLogger(__name__).info("Profile DB %s loaded: %d rows", self.path, rows)
        finally:
            with self.lock:
                self.checking = False

    def get(self, uid):
        self.poll()
        with self.lock:
            self._check_pid()
            if self.conn is None:
                return None
            try:
                row = self.conn.execute(
                    "SELECT likes, dislikes FROM profiles WHERE user_id = ?", (uid,)).fetchone()
            except sqlite3.Error as exc:
                logging.getLogger(__name__).warning("Profile DB %s unusable (%s); using the API only",
                                                    self.path, exc)
                self.conn = None   # The next file change (new sig) reopens it.
                return None
        if row is None:
            return None
        return {"user_id": uid, "self_description_likes": row[0] or "",
                "self_description_dislikes": row[1] or ""}

    def age(self, uid):
        """The user's age from the `age` column, or None (unknown user, no age, old file)."""
        self.poll()
        with self.lock:
            self._check_pid()
            if self.conn is None or not self.has_age:
                return None
            try:
                row = self.conn.execute("SELECT age FROM profiles WHERE user_id = ?",
                                        (uid,)).fetchone()
            except sqlite3.OperationalError as exc:
                if "no such column" in str(exc):
                    self.has_age = False   # until the file changes
                    logging.getLogger(__name__).warning(
                        "Profile DB %s has no age column; age filter sees no ages", self.path)
                return None
            except sqlite3.Error:
                return None
        if row is None or not isinstance(row[0], int):
            return None
        return row[0]

    def info(self):
        """For /health: path, rows and age of the file being served."""
        self.poll()
        with self.lock:
            mtime, rows = self.mtime, self.rows
        return {"path": self.path, "loaded": rows is not None, "rows": rows,
                "mtime": datetime.fromtimestamp(mtime, timezone.utc).isoformat(timespec="seconds")
                if mtime else None,
                "age_seconds": round(time.time() - mtime) if mtime else None}


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class FetchStats:
    """
    Outcome counts for the last `window` fetches, reported by /health (per
    worker), and exported as team24_profile_fetch_total (all workers).
    """
    OUTCOMES = ("ok", "not_found", "error", "timeout")

    def __init__(self, window=200):
        self.recent = deque(maxlen=window)
        self.totals = dict.fromkeys(self.OUTCOMES + ("wait_timeout", "busy"), 0)
        self.last = {}
        self.lock = threading.Lock()

    def record(self, outcome):
        record_profile_fetch(outcome)
        with self.lock:
            self.totals[outcome] += 1
            if outcome in self.OUTCOMES:
                self.recent.append(outcome)
                self.last[outcome] = _utc_now()

    def snapshot(self):
        with self.lock:
            recent = dict.fromkeys(self.OUTCOMES, 0)
            for outcome in self.recent:
                recent[outcome] += 1
            failed = recent["error"] + recent["timeout"]
            n = len(self.recent)
            return {
                "recent": recent,
                "window": n,
                # Not found counts as a working API. Unknown until 10 samples.
                "healthy": None if n < 10 else failed / n < 0.5,
                "totals": dict(self.totals),
                "last_ok_at": self.last.get("ok"),
                "last_failure_at": max((self.last[k] for k in ("error", "timeout") if k in self.last),
                                       default=None),
            }


class ProfileStore:
    def __init__(self, initial=None, fetcher=None, maxsize=50000, ttl=DEFAULT_TTL, negative_ttl=30,
                 workers=4, wait_seconds=0.12, error_ttl=5, db_path=None):
        if min(maxsize, workers, ttl, negative_ttl, error_ttl) <= 0 or wait_seconds < 0:
            raise ValueError("Invalid profile cache limits")
        self.fetcher = fetcher
        self.maxsize, self.ttl, self.negative_ttl = maxsize, ttl, negative_ttl
        self.workers, self.wait_seconds = workers, wait_seconds
        self.error_ttl = error_ttl
        self.error_log = ErrorLog()
        self.cooldown = Cooldown()
        self.db = ProfileDB(db_path) if db_path else None
        self.error_uids = set()  # Failed lookups that get the short error_ttl.
        self.cache = OrderedDict()
        self.stats = FetchStats()
        self.closed = False
        # The fetch pool is created lazily, per process: gunicorn loads the
        # app in the master (preload_app) and forks workers, and threads
        # don't survive a fork.
        self._reset_for_process()
        for uid, profile in (initial or {}).items():
            self._put(str(uid), clean_profile(uid, profile))

    def _reset_for_process(self):
        self.lock = threading.RLock()
        self.inflight = {}
        self.executor = None
        self.pid = os.getpid()

    def db_info(self):
        return self.db.info() if self.db is not None else None

    def age(self, uid):
        """The user's age from the profile DB (serving/safety.py), or None."""
        return self.db.age(str(uid)) if self.db is not None else None

    def poll_db(self):
        if self.db is not None:
            self.db.poll()

    def _executor(self):
        if self.pid != os.getpid():
            self._reset_for_process()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="profile")
        return self.executor

    def _put(self, uid, value):
        if value is not None:
            ttl = self.ttl
        elif uid in self.error_uids:
            ttl = self.error_ttl
        else:
            ttl = self.negative_ttl
        self.error_uids.discard(uid)
        expiry = time.monotonic() + ttl
        self.cache[uid] = (expiry, value)
        self.cache.move_to_end(uid)
        while len(self.cache) > self.maxsize:
            self.cache.popitem(last=False)

    def _fetch(self, uid):
        try:
            # Not every fetcher returns a cleaned profile (tests pass fakes
            # that don't), so clean again; it is idempotent.
            profile = clean_profile(uid, self.fetcher(uid))
            self.stats.record("ok" if profile is not None else "not_found")
            self.cooldown.reset()
            return profile
        except (FetchTimeout, TimeoutError, socket.timeout):
            self.stats.record("timeout")
        except ProfileAPIError as exc:
            self.stats.record("error")
            if exc.status == 429:
                length = self.cooldown.trip(exc.retry_after)
                self.error_log.note(f"cooling down {length:g}s after HTTP 429")
            self.error_log.record(exc.status)
            self._mark_error(uid)
        except Exception:
            self.stats.record("error")
            self._mark_error(uid)
        return None

    def _mark_error(self, uid):
        with self.lock:
            self.error_uids.add(uid)

    def _complete(self, uid, future):
        with self.lock:
            self.inflight.pop(uid, None)
            if not future.cancelled():
                self._put(uid, future.result())

    def get(self, uid):
        uid = str(uid)
        if not valid_uid(uid):
            return None
        profile, source = self._lookup(uid)
        record_profile_lookup(source)
        return profile

    def _lookup(self, uid):
        """(profile or None, source) with source one of cache, db, api, none."""
        if self.pid != os.getpid():
            self._reset_for_process()
        stale = None
        with self.lock:
            cached = self.cache.get(uid)
            if cached:
                expiry, stale = cached
                self.cache.move_to_end(uid)
                if expiry > time.monotonic() or self.fetcher is None:
                    return stale, "cache" if stale is not None else "none"
        if self.db is not None:
            found = self.db.get(uid)
            if found is not None:
                return found, "db"
        with self.lock:
            fallback = (stale, "cache" if stale is not None else "none")
            if self.closed or self.fetcher is None:
                return fallback
            if self.cooldown.active():
                self.stats.record("busy")   # The API asked us to slow down: don't call it.
                return fallback
            future = self.inflight.get(uid)
            if future is None:
                if len(self.inflight) >= self.workers:
                    self.stats.record("busy")
                    return fallback  # All fetch workers are occupied.
                future = self._executor().submit(self._fetch, uid)
                self.inflight[uid] = future
                future.add_done_callback(lambda done: self._complete(uid, done))
        if stale is not None:
            return stale, "cache"  # Refresh stale valid profiles without waiting.
        try:
            profile = future.result(timeout=self.wait_seconds)
            return profile, "api" if profile is not None else "none"
        except TimeoutError:
            self.stats.record("wait_timeout")
            return None, "none"  # The fetch continues in its worker.

    def close(self):
        with self.lock:
            self.closed = True
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
