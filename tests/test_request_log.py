"""The durable per-request log (serving/request_log.py, M3 X3/X6)."""
import json
import os
import queue

from serving.request_log import FIELDS, RequestLog, open_log


def rows_in(directory):
    """Every row in the directory, in file order: readers glob, so tests do too."""
    out = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(".jsonl"):
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                out.extend(json.loads(line) for line in handle if line.strip())
    return out


def write_and_drain(log, *rows):
    for row in rows:
        assert log.write(row) is True
    assert log.wait_until_idle(), "writer thread did not drain the queue"


# ------------------------------------------------------------------ switching

def test_open_log_returns_none_when_no_directory_is_configured():
    assert open_log("") is None
    assert open_log("   ") is None
    assert open_log(None) is None


def test_open_log_builds_a_log_for_a_directory(tmp_path):
    log = open_log(f"  {tmp_path}  ")
    assert isinstance(log, RequestLog)
    assert log.directory == str(tmp_path)


# -------------------------------------------------------------------- writing

def test_a_row_lands_on_disk_as_one_json_line(tmp_path):
    log = RequestLog(str(tmp_path))
    try:
        write_and_drain(log, {"request_id": "abc", "recs": ["1", "2"]})
        assert rows_in(tmp_path) == [{"request_id": "abc", "recs": ["1", "2"]}]
    finally:
        log.close()


def test_rows_are_appended_in_order(tmp_path):
    log = RequestLog(str(tmp_path))
    try:
        write_and_drain(log, *({"n": i} for i in range(25)))
        assert [row["n"] for row in rows_in(tmp_path)] == list(range(25))
    finally:
        log.close()


def test_the_directory_is_created_if_it_does_not_exist(tmp_path):
    target = tmp_path / "nested" / "request-log"
    log = RequestLog(str(target))
    try:
        write_and_drain(log, {"n": 1})
        assert rows_in(target) == [{"n": 1}]
    finally:
        log.close()


def test_the_file_name_carries_the_date_and_the_pid(tmp_path):
    # One file per process per day: two app containers overlap during a
    # blue/green swap and must not append to the same file.
    log = RequestLog(str(tmp_path))
    try:
        write_and_drain(log, {"n": 1})
        name = next(n for n in os.listdir(tmp_path) if n.endswith(".jsonl"))
        assert name.startswith("requests-")
        assert name.endswith(f"-{os.getpid()}.jsonl")
    finally:
        log.close()


def test_a_value_json_cannot_encode_does_not_lose_the_row(tmp_path):
    log = RequestLog(str(tmp_path))
    try:
        write_and_drain(log, {"n": 1, "odd": object()})
        row = rows_in(tmp_path)[0]
        assert row["n"] == 1 and isinstance(row["odd"], str)
    finally:
        log.close()


# ----------------------------------------------------------------- fail-open

def test_an_unusable_directory_never_raises_and_serving_continues(tmp_path):
    # The parent is a file, so makedirs fails. write() must report False
    # rather than propagate: a broken log cannot cost a response.
    blocker = tmp_path / "a-file"
    blocker.write_text("not a directory")
    log = RequestLog(str(blocker / "request-log"))
    assert log.write({"n": 1}) is False
    assert log.write({"n": 2}) is False      # stays disabled, still silent


def test_a_full_queue_drops_the_row_instead_of_blocking(tmp_path):
    # A writer that blocked would cost graded requests: the nginx edge gives
    # up on gunicorn after 450 ms and serves its own list. Swapping in a
    # pre-filled queue that nothing drains makes the drop path deterministic.
    log = RequestLog(str(tmp_path), queue_max=1)
    try:
        write_and_drain(log, {"n": "first"})
        stalled = queue.Queue(maxsize=1)
        stalled.put({"n": "occupying the only slot"})
        log._queue = stalled
        assert log.write({"n": "dropped"}) is False
        assert [row["n"] for row in rows_in(tmp_path)] == ["first"]
    finally:
        log.close()


def test_queue_max_is_never_zero(tmp_path):
    assert RequestLog(str(tmp_path), queue_max=0).queue_max >= 1
    assert RequestLog(str(tmp_path), queue_max=None).queue_max >= 1


# -------------------------------------------------------------------- schema

def test_fields_lists_what_the_analysis_and_provenance_tools_read():
    # M3 task 9 reads these files, so the schema is pinned here on purpose:
    # dropping or renaming a field should fail a test, not a teammate's tool.
    assert FIELDS == (
        "request_id", "ts", "user_id", "route", "experiment", "variant",
        "model_version", "cold_start_version", "recs", "latency_ms",
    )
