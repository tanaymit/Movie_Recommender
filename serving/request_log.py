"""
Durable per-request log, for experiments (M3 X3) and provenance (M3 X6).

What the app logs today goes to stdout and from there to Docker's json-file
driver, capped at 10 x 50 MB by scripts/deploy_docker.sh -- about four days at
7 req/s. An experiment that runs for a week loses its own beginning. The line
does not carry the recommended list either, so Hit@k per arm cannot be
computed from it at all. This module appends one JSON object per request to a
file on a mounted volume instead.

Off the request path. The caller only does put_nowait() on a bounded queue;
one daemon thread per worker process drains it. A full queue drops the row and
counts it. That trade is deliberate: the nginx edge gives up on gunicorn after
450 ms and answers with its own popular list, so a writer that blocked would
cost us real graded requests *and* the telemetry describing them.

Started lazily. deploy/gunicorn.conf.py sets preload_app, so the app is
imported in the master before it forks and a thread started at import time
would exist in no worker. The writer is created on first use in whichever
process calls it -- the same reason serving/user_profiles.py builds its fetch
pool lazily.

One file per process per day:

    <dir>/requests-<YYYYMMDD>-<host>-<pid>.jsonl

Two app containers are briefly alive during a blue/green swap, and appending
to one shared file from several processes risks interleaved lines. Readers
should glob the directory -- see docs/m3/experimentation.md.

Rows are flushed line by line. At 7 req/s that costs nothing, it means a
`tail -1` shows the current request, and an abruptly killed container loses
only what is still queued.
"""

import json
import logging
import os
import queue
import socket
import threading
import time
from datetime import datetime, timezone

from serving.metrics import record_request_log

logger = logging.getLogger("recommendation_service.request_log")

# ~10k rows is about 20 minutes of traffic at 7 req/s: enough to ride out a
# slow disk, small enough that a wedged writer cannot grow the heap unbounded.
DEFAULT_QUEUE_MAX = 10_000

# The row schema, in one place because M3 task 9 (provenance) reads these
# files. Documented in docs/m3/experimentation.md; tests assert on this tuple.
FIELDS = (
    "request_id",          # uuid4 hex, unique per answered request
    "ts",                  # ISO 8601 UTC, when the response was produced
    "user_id",             # as requested; "" for invalid/unroutable requests
    "route",               # serving.metrics route: known/cold_start/.../error
    "experiment",          # experiment name, or None when none is configured
    "variant",             # assigned arm, or None when not enrolled
    "model_version",       # the bundle that produced this list
    "cold_start_version",  # cold-start artifact version, or None
    "recs",                # the list actually returned, in order
    "latency_ms",          # time to produce the response
)


class RequestLog:
    """
    Append-only JSONL sink. Every method is safe to call from any thread and
    never raises: a broken log must not cost a response.
    """

    def __init__(self, directory, queue_max=DEFAULT_QUEUE_MAX):
        self.directory = directory
        self.queue_max = max(1, int(queue_max or DEFAULT_QUEUE_MAX))
        self._queue = None
        self._thread = None
        self._pid = None
        self._lock = threading.Lock()
        self._handle = None
        self._open_path = None
        self._disabled = False
        self._host = socket.gethostname().split(".")[0]

    # ------------------------------------------------------------- producer

    def write(self, row):
        """Queue one row. Never blocks, never raises. True if it was queued."""
        try:
            pending = self._writer_queue()
            if pending is None:
                return False
            pending.put_nowait(row)
            return True
        except queue.Full:
            # Visible as a counter rather than a silent gap in the analysis.
            record_request_log("dropped")
            return False
        except Exception:
            self._disable("Request log is unusable; serving without it")
            return False

    def _writer_queue(self):
        """This process's queue, starting its writer thread on first use."""
        if self._pid == os.getpid():
            return self._queue
        with self._lock:
            pid = os.getpid()
            if self._pid == pid:          # another thread won the race
                return self._queue
            if self._disabled:
                return None
            try:
                os.makedirs(self.directory, exist_ok=True)
            except OSError as exc:
                self._disable(f"Request log directory {self.directory} is unusable ({exc})")
                return None
            # Anything inherited across the fork belongs to the master.
            self._handle, self._open_path = None, None
            self._queue = queue.Queue(maxsize=self.queue_max)
            self._thread = threading.Thread(
                target=self._drain, args=(self._queue,), name="request-log", daemon=True)
            self._pid = pid
            self._thread.start()
            return self._queue

    # ------------------------------------------------------------- consumer

    def _drain(self, pending):
        """Writer thread: one line per row until the process exits."""
        while True:
            row = pending.get()
            try:
                if not self._disabled:
                    self._append(row)
                    record_request_log("written")
            except Exception as exc:
                self._disable(f"Request log write failed ({exc})")
            finally:
                pending.task_done()

    def _append(self, row):
        path = self._path()
        if path != self._open_path:
            if self._handle is not None:
                self._handle.close()
            self._handle = open(path, "a", encoding="utf-8")
            self._open_path = path
        # default=str so an unexpected value can never raise mid-line and
        # leave a half-written row behind.
        self._handle.write(json.dumps(row, separators=(",", ":"), default=str) + "\n")
        self._handle.flush()

    def _path(self):
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        return os.path.join(self.directory, f"requests-{day}-{self._host}-{os.getpid()}.jsonl")

    def _disable(self, message):
        """Stop trying, once, loudly. Serving continues unaffected."""
        if not self._disabled:
            self._disabled = True
            logger.error("%s; continuing without a request log", message)
        record_request_log("error")

    # ---------------------------------------------------------------- tests

    def wait_until_idle(self, timeout=2.0):
        """Block until the queue has drained. For tests; not used in serving."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue is None or self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.005)
        return False

    def close(self):
        """Flush and release the file handle. For tests and a clean shutdown."""
        handle, self._handle, self._open_path = self._handle, None, None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass


def open_log(directory, queue_max=DEFAULT_QUEUE_MAX):
    """A RequestLog for this directory, or None when logging is switched off."""
    if not (directory or "").strip():
        return None
    return RequestLog(directory.strip(), queue_max=queue_max)
