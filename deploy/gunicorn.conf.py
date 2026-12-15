"""
Gunicorn settings for the inference service (used by the Dockerfile).

Sizing: ~8 req/s from the graders with a 600 ms deadline. A Model B request
is ~3 ms of CPU; the cost to hide is the cold-start profile lookup, which can
block a request for up to 120 ms on the User API. Threads cover that wait:
2 x 16 = 32 requests in flight (was 2 x 4 = 8, so 8 slow lookups at once
stalled every other request). Measured on --cpus 2, bursts of 50/100/200
concurrent mixed known and cold-start requests: p95 84/99/148 ms with
2 x 16 (2 x 4: 92/52/129; 3 x 16: 81/70/144). CPU, not threads, bounds a
burst of fast requests, so a third worker buys nothing for ~60 MB more
(memory after the bursts: 2 x 4 366 MB, 2 x 16 385 MB, 3 x 16 445 MB; the
model pages are shared after the preload fork).

In production the nginx edge (deploy/nginx/team24.conf) sits in front: it
absorbs slow clients and malformed requests and answers the popular list
when gunicorn is slower than 450 ms, so gunicorn only ever sees complete,
well-formed GETs from 127.0.0.1.

preload_app: the master loads the model once, BEFORE it opens the listening
socket, so a starting container refuses connections instead of accepting
requests it can't answer yet, and workers share the model pages after fork.
Nothing started before the fork holds threads or connections: the profile
store creates its fetch pool lazily in each worker (serving/user_profiles.py)
and fetches open a fresh connection each time. BLAS thread pools are pinned
to one thread in the Dockerfile (OPENBLAS_NUM_THREADS=1).

Metrics: with PROMETHEUS_MULTIPROC_DIR set (the Dockerfile sets it, on the
/tmp tmpfs) every process writes its metric values to files there and
/metrics merges them (serving/metrics.py). The master empties the directory
in on_starting, so a restarted container doesn't carry old counts; that runs
after preload, so the master's own pre-fork values are discarded, which is
why workers publish the model gauges themselves. child_exit drops a dead
worker's live-gauge files.

Metrics directory growth: gunicorn never recycles workers here (no
max_requests), but a crashed or timed-out worker is replaced, and each dead
worker would leave its counter/histogram files behind for every later
scrape to merge. child_exit folds them into one *_archive.db per type, so
the directory holds at most (live workers + 1) files per metric type
however often workers die.

Override with WEB_CONCURRENCY / GUNICORN_THREADS / PORT / GUNICORN_KEEPALIVE
/ GUNICORN_BIND (default 0.0.0.0:$PORT).
"""
import os

bind = os.environ.get("GUNICORN_BIND") or f"0.0.0.0:{os.environ.get('PORT', '8082')}"
workers = int(os.environ.get("WEB_CONCURRENCY", "2"))
worker_class = "gthread"
threads = int(os.environ.get("GUNICORN_THREADS", "16"))
# A burst waits in the kernel queue instead of being refused.
backlog = 2048
preload_app = True
# Default request-line limit is 4094 bytes, so a 5000-char user ID got a 400
# from gunicorn before reaching the app. gunicorn caps this setting at 8190
# bytes whatever is configured (a 9000-byte line still gets a 400), so IDs
# over that only get a 200 behind the nginx edge, which answers anything over
# 2 KB itself. 0 would mean unlimited.
limit_request_line = 16384
# Model loading takes a few seconds; requests themselves are far below this.
timeout = 60
graceful_timeout = 20
# Close each connection after its response, as the M1 Flask server did. With
# keep-alive the grader's client reused idle connections that gunicorn was
# closing, and about 1 in 800 requests got "Connection reset" (Kafka log,
# 2026-10-22). Opening a connection per request is cheap at ~7 req/s.
# Behind the edge this stays 0 and nginx keeps no upstream pool: measured at
# 50 req/s through nginx, a 32-connection pool (with keepalive 75 here) gave
# p50 2.7 ms vs 3.1 ms and the same p95/p99 and burst latencies, while a pool
# brings back the idle-connection close race and pins connections to
# whichever worker accepted them.
keepalive = int(os.environ.get("GUNICORN_KEEPALIVE", "0"))
# The app logs every request with its latency; skip a second access log.
accesslog = None
errorlog = "-"
loglevel = "info"
# Heartbeat files on tmpfs, so the container can run with a read-only root.
worker_tmp_dir = "/dev/shm"
# gunicorn >= 25 opens a control socket under $HOME by default; the image's
# user has no home and the root filesystem is read-only, so turn it off.
control_socket_disable = True


PROMETHEUS_MULTIPROC_DIR = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
if PROMETHEUS_MULTIPROC_DIR:
    # Must exist before preload imports the app (metric values are created at
    # import time). Creating it is idempotent, so a config reload is harmless.
    # If it can't be created (read-only root without the /tmp tmpfs), serve
    # anyway with per-worker metrics rather than fail to start.
    try:
        os.makedirs(PROMETHEUS_MULTIPROC_DIR, exist_ok=True)
    except OSError as exc:
        print(f"PROMETHEUS_MULTIPROC_DIR unusable ({exc}); metrics are per worker", flush=True)
        os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
        PROMETHEUS_MULTIPROC_DIR = None


def on_starting(server):
    """Start every run with empty metrics (once, in the master)."""
    if not PROMETHEUS_MULTIPROC_DIR:
        return
    for name in os.listdir(PROMETHEUS_MULTIPROC_DIR):
        if name.endswith(".db"):
            try:
                os.remove(os.path.join(PROMETHEUS_MULTIPROC_DIR, name))
            except FileNotFoundError:
                pass


# Metric types whose values add up across processes; a dead worker's share is
# folded into <type>_archive.db (MultiProcessCollector sums every *.db file
# of a type, and ignores the pid part of the name for these types).
_ARCHIVED_TYPES = ("counter", "histogram", "summary")


def compact_dead_worker(pid, path):
    """Fold a dead worker's summable metric files into the archive files.

    Totals are unchanged (archive + live files = what the scrape saw before),
    and the directory stops growing with every worker that ever died. A
    scrape that runs in the instant between the archive write and the
    delete can count that worker twice; worker deaths are rare enough that
    this is accepted. Only the master calls this, so archives have a single
    writer.
    """
    from prometheus_client.mmap_dict import MmapedDict

    for typ in _ARCHIVED_TYPES:
        dead = os.path.join(path, f"{typ}_{pid}.db")
        if not os.path.exists(dead):
            continue
        archive = MmapedDict(os.path.join(path, f"{typ}_archive.db"))
        try:
            for key, value, timestamp, _ in MmapedDict.read_all_values_from_file(dead):
                current, _ = archive.read_value(key)
                archive.write_value(key, current + value, timestamp)
        finally:
            archive.close()
        os.remove(dead)


def child_exit(server, worker):
    """Forget a dead worker's live gauges; fold its counters into the archive."""
    if PROMETHEUS_MULTIPROC_DIR:
        from prometheus_client import multiprocess
        multiprocess.mark_process_dead(worker.pid, PROMETHEUS_MULTIPROC_DIR)
        try:
            compact_dead_worker(worker.pid, PROMETHEUS_MULTIPROC_DIR)
        except Exception as exc:  # metrics must never take the master down
            server.log.warning("could not compact metrics of worker %s: %s", worker.pid, exc)
