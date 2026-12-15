"""M3: fresh data merges into a rolling raw window (pipeline/merge.py) and ingest resumes by offset."""

import json
import os

import pytest

from pipeline import ingest, merge

RH, WH = "timestamp,user_id,movie_id,rating\n", "timestamp,user_id,movie_id,minute_segment\n"


def ts(day, hour, minute=0, sec=0):
    return f"2026-11-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}"


def write(d, ratings=(), watches=()):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "ratings.csv"), "w") as f:
        f.write(RH + "".join(f"{t},{u},{m},{r}\n" for t, u, m, r in ratings))
    with open(os.path.join(d, "watches.csv"), "w") as f:
        f.write(WH + "".join(f"{t},{u},{m},{s}\n" for t, u, m, s in watches))


def read(d, name):
    return open(os.path.join(d, name)).read().splitlines()[1:]


@pytest.fixture
def dirs(tmp_path):
    return str(tmp_path / "raw"), str(tmp_path / "raw.new"), tmp_path


def test_appends_only_the_new_events_and_keeps_the_old(dirs):
    raw, new, _ = dirs
    write(raw, [(ts(10, 1), 1, "a", 5)], [(ts(10, 1), 1, "a", 0), (ts(10, 2), 1, "a", 1)])
    write(new, [(ts(10, 5), 2, "b", 7)], [(ts(10, 5), 2, "b", 0)])
    s = merge.merge_raw(new, raw)
    assert read(raw, "ratings.csv") == [f"{ts(10, 1)},1,a,5", f"{ts(10, 5)},2,b,7"]
    assert len(read(raw, "watches.csv")) == 3
    assert s["files"]["watches.csv"]["new_rows_added"] == 1 and s["bound_by"] == "window-days"


def test_exact_duplicates_in_the_overlap_are_dropped_not_legit_repeats(dirs):
    raw, new, _ = dirs
    write(raw, [], [(ts(10, 1), 1, "a", 0), (ts(10, 2), 1, "a", 1)])
    # the first new row re-reads an existing event; the second is genuinely new
    write(new, [(ts(10, 3), 9, "z", 5)], [(ts(10, 2), 1, "a", 1), (ts(10, 3), 1, "a", 2)])
    s = merge.merge_raw(new, raw)
    assert read(raw, "watches.csv") == [f"{ts(10, 1)},1,a,0", f"{ts(10, 2)},1,a,1", f"{ts(10, 3)},1,a,2"]
    assert s["files"]["watches.csv"]["duplicates_dropped"] == 1


def test_window_is_trimmed_by_event_time_ending_at_the_newest_event(dirs):
    raw, new, _ = dirs
    write(raw, [(ts(1, 0), 1, "old", 5), (ts(6, 0), 1, "mid", 5)],
          [(ts(1, 0), 1, "old", 0), (ts(6, 0), 1, "mid", 0)])
    write(new, [(ts(10, 0), 2, "new", 5)], [(ts(10, 0), 2, "new", 0)])
    merge.merge_raw(new, raw, window_days=5)        # window start = day 5
    assert [l.split(",")[2] for l in read(raw, "ratings.csv")] == ["mid", "new"]
    assert [l.split(",")[2] for l in read(raw, "watches.csv")] == ["mid", "new"]


def test_watch_cap_binds_and_ratings_are_cut_at_the_same_instant(dirs):
    raw, new, _ = dirs
    w = [(ts(10, h), 1, f"m{h}", 0) for h in range(10)]
    r = [(ts(10, h, 30), 1, f"m{h}", 5) for h in range(10)]
    write(raw, r[:5], w[:5])
    write(new, r[5:], w[5:])
    s = merge.merge_raw(new, raw, window_days=7, max_watch_events=4)
    assert [l.split(",")[2] for l in read(raw, "watches.csv")] == ["m6", "m7", "m8", "m9"]
    # ratings at hh:30 are cut at the first kept watch (06:00), not at their own 4th-newest
    assert [l.split(",")[2] for l in read(raw, "ratings.csv")] == ["m6", "m7", "m8", "m9"]
    assert s["bound_by"] == "max-watch-events" and s["window_start"] == ts(10, 6)


def test_previous_files_are_kept_as_the_rollback_copy_and_state_moves_last(dirs):
    raw, new, tmp = dirs
    write(raw, [(ts(10, 1), 1, "a", 5)], [(ts(10, 1), 1, "a", 0)])
    json.dump({"old": True}, open(os.path.join(raw, ingest.OFFSETS_FILE), "w"))
    write(new, [(ts(10, 2), 1, "b", 5)], [(ts(10, 2), 1, "b", 0)])
    json.dump({"partitions": {"0": 42}}, open(os.path.join(new, ingest.OFFSETS_FILE), "w"))
    json.dump({"ingested_at": "2026-11-10T02:00:00+00:00"}, open(os.path.join(new, ingest.STATS_FILE), "w"))
    merge.merge_raw(new, raw)
    assert read(str(tmp / "raw.prev"), "ratings.csv") == [f"{ts(10, 1)},1,a,5"]
    assert json.load(open(os.path.join(raw, ingest.OFFSETS_FILE)))["partitions"] == {"0": 42}
    assert json.load(open(os.path.join(raw, ingest.STATS_FILE)))["merge"]["window_end"] == ts(10, 2)
    assert not os.path.exists(os.path.join(raw, ".merge-tmp"))


def test_first_run_without_existing_raw_and_empty_new_ingest(dirs):
    raw, new, _ = dirs
    write(new, [(ts(10, 2), 1, "b", 5)], [(ts(10, 2), 1, "b", 0)])
    merge.merge_raw(new, raw)
    assert len(read(raw, "watches.csv")) == 1
    write(new, [], [])
    with pytest.raises(merge.MergeError):
        merge.merge_raw(new, raw)
    assert len(read(raw, "watches.csv")) == 1        # history untouched


def test_a_gap_before_the_new_data_is_reported(dirs, capsys):
    raw, new, _ = dirs
    write(raw, [], [(ts(10, 0), 1, "a", 0)])
    write(new, [], [(ts(10, 6), 1, "b", 0)])
    assert merge.merge_raw(new, raw)["gap_hours_before_new_data"] == 6.0
    assert "never ingested" in capsys.readouterr().out


# ---- offset-based resume in ingest -------------------------------------------------

class Msg:
    def __init__(self, partition, offset, value):
        self.topic, self.partition, self.offset, self.value = "t", partition, offset, value


class FakeConsumer:
    def __init__(self, logs):
        self.logs, self.pos, self.closed = logs, {}, False

    def partitions_for_topic(self, t):
        return set(self.logs)

    def assign(self, tps):
        self.tps = tps

    def end_offsets(self, tps):
        return {tp: len(self.logs[tp.partition]) for tp in tps}

    def beginning_offsets(self, tps):
        return {tp: 0 for tp in tps}

    def seek(self, tp, off):
        self.pos[tp.partition] = off

    def pause(self, tp):
        pass

    def close(self):
        self.closed = True

    def __iter__(self):
        for p in sorted(self.logs):
            for off in range(self.pos.get(p, 0), len(self.logs[p])):
                yield Msg(p, off, self.logs[p][off])


def lines(n, start=0):
    return [f"2026-11-10T00:{(start + i) // 60 % 60:02d}:{(start + i) % 60:02d},{i % 7 + 1},GET /data/m/film{i % 5}+2000/{i % 9}.mpg"
            for i in range(n)]


def test_ingest_resumes_from_saved_offsets_without_overlap_or_gap(tmp_path):
    pytest.importorskip("kafka")
    logs = {0: lines(10), 1: lines(10, 100)}
    out = str(tmp_path / "stage")
    ingest.ingest(num_messages=1000, consumer=FakeConsumer(logs), raw_dir=out, topic="t")
    first = ingest.read_offsets(os.path.join(out, ingest.OFFSETS_FILE), "t")
    assert first == {0: 10, 1: 10}
    logs[0] += lines(4, 200); logs[1] += lines(6, 300)
    out2 = str(tmp_path / "stage2")
    ingest.ingest(num_messages=1000, consumer=FakeConsumer(logs), raw_dir=out2, topic="t",
                  resume_from=os.path.join(out, ingest.OFFSETS_FILE))
    stats = json.load(open(os.path.join(out2, ingest.STATS_FILE)))
    assert stats["rows"]["watches.csv"] == 10                      # only the 4 + 6 new ones
    assert stats["partitions"]["0"]["resumed_from"] == 10 and stats["partitions"]["0"]["gap"] == 0
    assert ingest.read_offsets(os.path.join(out2, ingest.OFFSETS_FILE)) == {0: 14, 1: 16}


def test_resume_is_capped_and_missing_or_foreign_offsets_read_the_newest_window(tmp_path):
    pytest.importorskip("kafka")
    logs = {0: lines(100), 1: lines(100, 100)}
    state = tmp_path / "off.json"
    state.write_text(json.dumps({"topic": "t", "partitions": {"0": 5, "1": 5}}))
    ingest.ingest(num_messages=20, consumer=FakeConsumer(logs), raw_dir=str(tmp_path / "a"), topic="t",
                  resume_from=str(state))
    stats = json.load(open(tmp_path / "a" / ingest.STATS_FILE))
    assert stats["rows"]["watches.csv"] == 20 and stats["partitions"]["0"]["gap"] == 85
    assert ingest.read_offsets(str(tmp_path / "nothing.json")) == {}
    state.write_text(json.dumps({"topic": "other", "partitions": {"0": 5}}))
    assert ingest.read_offsets(str(state), "t") == {}


def test_a_bad_ingest_fails_its_quality_gate_before_anything_is_merged(tmp_path):
    pytest.importorskip("kafka")
    raw = str(tmp_path / "raw")
    write(raw, [(ts(10, 1), 1, "a", 5)], [(ts(10, 1), 1, "a", 0)])
    logs = {0: ["garbage"] * 50, 1: ["more garbage"] * 50}
    stage = str(tmp_path / "stage")
    with pytest.raises(ingest.QualityGateError):
        ingest.ingest(num_messages=100, consumer=FakeConsumer(logs), raw_dir=stage, topic="t")
    assert not os.path.exists(os.path.join(stage, "watches.csv"))
    assert not os.path.exists(os.path.join(stage, ingest.OFFSETS_FILE))   # offsets only move on success
    with pytest.raises(merge.MergeError):
        merge.merge_raw(stage, raw)
    assert read(raw, "watches.csv") == [f"{ts(10, 1)},1,a,0"]
