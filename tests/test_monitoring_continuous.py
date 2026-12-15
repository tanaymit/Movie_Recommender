"""Continuous accuracy / cost / drift in the Kafka exporter (continuous.py)."""

import json
import random
from datetime import datetime, timedelta

import pytest

from monitoring.kafka_exporter import exporter
from monitoring.kafka_exporter.continuous import (Continuous, CostTracker, DriftMonitor, MovieTable,
                                                  OnlineAccuracy)
from monitoring.kafka_exporter.parsing import Observation, classify

T0 = datetime(2026, 11, 1, 12, 0, 0)
EPOCH = datetime(1970, 1, 1)


def sec(minutes=0.0, seconds=0.0):
    return (T0 - EPOCH).total_seconds() + minutes * 60 + seconds


def iso(ts):
    return (EPOCH + timedelta(seconds=ts)).isoformat()


def rec_line(ts, user, movies, status=200, ms=120):
    if status == 200:
        return f"{iso(ts)},{user},recommendation request s1:8082, status 200, result: {', '.join(movies)}, {ms} ms"
    return f"{iso(ts)},{user},recommendation request s1:8082, status {status}, result: Connection refused, {ms} ms"


def watch_line(ts, user, movie, minute=1):
    return f"{iso(ts)},{user},GET /data/m/{movie}/{minute}.mpg"


def feed(cont, lines):
    for line in lines:
        obs = classify(line)
        cont.observe(obs, obs.event_time)


def movies_file(tmp_path, rows):
    path = tmp_path / "movies.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


MOVIES = [
    {"id": "a+1990", "license_cost": 1.0, "cost": 1.0, "genres": [{"name": "Drama"}]},
    {"id": "b+1991", "license_cost": 2.5, "cost": 2.5, "genres": [{"name": "Drama"}, {"name": "War"}]},
    {"id": "c+1992", "license_cost": 0.5, "genres": [{"name": "Comedy"}]},
    {"id": "nocost+1993", "genres": [{"name": "Comedy"}]},
    {"id": "bad+1994", "license_cost": "NaN", "genres": []},
]


# ---------------------------------------------------------------- accuracy

def acc_for(lines, **kw):
    acc = OnlineAccuracy(min_eligible=1, **kw)
    cont = Continuous(accuracy=acc)
    feed(cont, lines)
    return acc


def test_hit_within_horizon_and_miss_outside():
    movies = ["a+1990", "b+1991"]
    acc = acc_for([
        rec_line(sec(0), 1, movies), watch_line(sec(59), 1, "a+1990"),     # hit at 59 min
        rec_line(sec(0, 1), 2, movies), watch_line(sec(61), 2, "a+1990"),  # 61 min: too late
        rec_line(sec(0, 2), 3, movies), watch_line(sec(5), 3, "c+1992"),   # not recommended
        rec_line(sec(0, 3), 4, movies), watch_line(sec(5), 4, "b+1991", minute=7),  # not a start
        watch_line(sec(200), 99, "c+1992"),                                # everything matured
    ])
    assert (acc.eligible_total, acc.hits_total) == (4, 1)
    assert not acc.pending            # all four matured; user 99 never made a request


def test_watch_before_or_at_request_time_is_not_a_hit():
    acc = acc_for([watch_line(sec(-1), 1, "a+1990"),
                   rec_line(sec(0), 1, ["a+1990"]),
                   rec_line(sec(0), 2, ["a+1990"]), watch_line(sec(0), 2, "a+1990"),
                   watch_line(sec(200), 9, "c+1992")])
    assert (acc.eligible_total, acc.hits_total) == (2, 0)


def test_next_request_closes_the_window_and_failed_requests_supersede():
    acc = acc_for([
        rec_line(sec(0), 1, ["a+1990"]),
        rec_line(sec(10), 1, ["b+1991"]),            # supersedes: a is judged only up to here
        watch_line(sec(20), 1, "a+1990"),            # belongs to nobody useful
        rec_line(sec(0), 2, ["a+1990"]),
        rec_line(sec(10), 2, [], status=500),        # failed request still supersedes
        watch_line(sec(20), 2, "a+1990"),
        watch_line(sec(200), 9, "c+1992"),
    ])
    # user 1: two eligible, no hit; user 2: one eligible (the failure is not), no hit
    assert (acc.eligible_total, acc.hits_total) == (3, 0)


def test_invalid_and_ambiguous_requests_are_not_scored():
    acc = acc_for([
        rec_line(sec(0), 1, ["a+1990"], ms=700),                         # over 600 ms
        rec_line(sec(0), 2, ["a+1990", "a+1990"]),                       # duplicate ids
        rec_line(sec(0), 3, ["a+1990"]), rec_line(sec(0), 3, ["b+1991"]),  # tie, different lists
        rec_line(sec(0), 4, ["a+1990"]), rec_line(sec(0), 4, ["a+1990"]),  # exact duplicate: one
        watch_line(sec(200), 9, "c+1992"),
    ])
    assert acc.eligible_total == 1


def test_rolling_window_forgets_old_outcomes():
    lines = [rec_line(sec(0), 1, ["a+1990"]), watch_line(sec(1), 1, "a+1990"),
             watch_line(sec(61), 9, "c+1992")]                  # request 1 matures at t=61
    acc = acc_for(lines)
    assert acc.window_counts() == (1, 1)
    acc.advance(sec(61 + 61))                                     # more than an hour later
    assert acc.window_counts() == (0, 0)
    assert acc.rate()[0] is None
    assert acc.eligible_total == 1                                # the counter keeps it


def test_min_eligible_hides_a_noisy_rate():
    acc = OnlineAccuracy(min_eligible=3)
    feed(Continuous(accuracy=acc), [rec_line(sec(0), 1, ["a+1990"]), watch_line(sec(90), 9, "c+1992")])
    assert acc.rate()[0] is None and acc.rate()[1] == 1


def test_pending_requests_are_bounded_and_evictions_are_unscored():
    acc = OnlineAccuracy(max_pending=50, min_eligible=1)
    cont = Continuous(accuracy=acc)
    for user in range(1, 501):
        feed(cont, [rec_line(sec(0, user), user, ["a+1990"])])
        assert len(acc.pending) <= 50
    assert acc.evicted_total == 450
    assert acc.eligible_total == 0                               # unknown outcome, not a miss


def test_matured_requests_leave_memory():
    acc = OnlineAccuracy(min_eligible=1)
    cont = Continuous(accuracy=acc)
    for user in range(1, 101):
        feed(cont, [rec_line(sec(0, user), user, ["a+1990"])])
    assert len(acc.pending) == 100
    feed(cont, [watch_line(sec(70), 999, "c+1992")])
    assert len(acc.pending) == 0 and acc.eligible_total == 100


def test_out_of_order_old_request_is_ignored():
    acc = acc_for([rec_line(sec(10), 1, ["a+1990"]), rec_line(sec(5), 1, ["b+1991"]),
                   watch_line(sec(11), 1, "a+1990"), watch_line(sec(200), 9, "c+1992")])
    assert (acc.eligible_total, acc.hits_total, acc.late_total) == (1, 1, 1)


def test_future_dated_events_do_not_mature_or_pollute():
    """Recorder drops events more than MAX_FUTURE_SECONDS ahead of the wall clock
    before they reach the trackers, so a 2099 line cannot mature everything."""
    now = sec(0)
    rec = exporter.Recorder(clock=lambda: now, continuous=Continuous(
        accuracy=OnlineAccuracy(min_eligible=1)))
    acc = rec.publisher.cont.accuracy
    for line in (rec_line(sec(0), 1, ["a+1990"]), "2099-01-01T00:00:00," + "1,GET /data/m/a+1990/1.mpg"):
        rec.record(classify(line))
    assert len(acc.pending) == 1 and acc.eligible_total == 0 and acc.newest == sec(0)


def _random_stream(seed, n_users=40, n_events=1500):
    rng = random.Random(seed)
    movies = [f"m{i}+2000" for i in range(15)]
    events = []
    for _ in range(n_events):
        ts = rng.uniform(0, 400 * 60)
        user = rng.randint(1, n_users)
        if rng.random() < 0.15:
            status = rng.choice([200, 200, 200, 500])
            events.append((ts, rec_line(sec(0, ts), user, rng.sample(movies, 5), status,
                                        ms=rng.choice([100, 650]))))
        else:
            events.append((ts, watch_line(sec(0, ts), user, rng.choice(movies), rng.choice([0, 1, 1, 2]))))
    events.sort()
    # Streams seen in Kafka are time-ordered per user; ties in time make W6 exclude
    # requests, which the streaming code does too (checked separately).
    return [line for _ts, line in events]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_streaming_matches_pipeline_online_on_a_random_stream(tmp_path, seed):
    """The streaming metric is the W6 metric: same counts as pipeline.online.evaluate
    once every request has matured or been superseded."""
    from pipeline import online
    lines = _random_stream(seed) + [watch_line(sec(0, 400 * 60 + 61 * 60), 9999, "m1+2000")]
    path = tmp_path / "log.txt"
    path.write_text("\n".join(lines) + "\n")
    batch = online.evaluate([str(path)], window_minutes=60, start_minute=1)["counts"]
    acc = acc_for(lines)
    assert acc.eligible_total == batch["eligible_requests"] > 50
    assert acc.hits_total == batch["hit_requests"]


# -------------------------------------------------------------------- cost

def tracker(tmp_path, **kw):
    movies = MovieTable(movies_file(tmp_path, MOVIES))
    return CostTracker(movies, **kw), movies


def test_movie_table_reads_cost_genres_and_rejects_bad_prices(tmp_path):
    movies = MovieTable(movies_file(tmp_path, MOVIES))
    assert movies.cost("a+1990") == 1.0 and movies.cost("c+1992") == 0.5   # cost fallback / license_cost
    assert movies.cost("nocost+1993") is None and movies.cost("bad+1994") is None
    assert (movies.missing_cost, movies.invalid_cost) == (1, 1)
    assert movies.genres_of("b+1991") == ("Drama", "War")
    assert MovieTable(str(tmp_path / "missing.jsonl")).costs == {}


def test_movie_table_reloads_when_the_file_changes(tmp_path):
    now = [0.0]
    path = movies_file(tmp_path, MOVIES[:1])
    movies = MovieTable(path, reload_seconds=60, clock=lambda: now[0])
    assert movies.cost("b+1991") is None
    movies_file(tmp_path, MOVIES)
    movies.maybe_reload()
    assert movies.cost("b+1991") is None                       # not yet: 60 s have not passed
    now[0] = 61
    movies.maybe_reload()
    assert movies.cost("b+1991") == 2.5


def test_play_counted_once_at_its_first_minute(tmp_path):
    cost, _ = tracker(tmp_path)
    assert cost.on_watch("1", sec(0), "a+1990", 0) is None             # not the start minute
    assert cost.on_watch("1", sec(1), "a+1990", 1) == (1.0, False)
    assert cost.on_watch("1", sec(1, 5), "a+1990", 1) is None          # repeated line
    assert cost.on_watch("1", sec(2), "a+1990", 2) is None             # later minute of same play
    assert cost.on_watch("2", sec(2), "a+1990", 1) == (1.0, False)     # another user
    assert cost.on_watch("1", sec(300), "a+1990", 1) == (1.0, False)   # re-watch 5 h later
    assert (cost.plays_priced, cost.cost_usd) == (3, 3.0)


def test_attribution_needs_the_movie_in_the_last_list_within_24h(tmp_path):
    cost, _ = tracker(tmp_path)
    cost.on_list("1", sec(0), ["a+1990", "b+1991"])
    assert cost.on_watch("1", sec(30), "b+1991", 1) == (2.5, True)
    assert cost.on_watch("1", sec(31), "c+1992", 1) == (0.5, False)     # not recommended
    cost.on_list("1", sec(60), ["c+1992"])                              # newer list replaces
    assert cost.on_watch("1", sec(61), "a+1990", 1) == (1.0, False)
    assert cost.on_watch("1", sec(25 * 60 + 100), "c+1992", 1) == (0.5, False)   # > 24 h
    assert (cost.attributed_plays, cost.attributed_cost_usd) == (1, 2.5)


def test_unknown_movie_is_unpriced_not_free(tmp_path):
    cost, _ = tracker(tmp_path)
    cost.on_list("1", sec(0), ["nocost+1993"])
    assert cost.on_watch("1", sec(1), "nocost+1993", 1) == (None, True)
    assert cost.on_watch("1", sec(1), "never+seen", 1) == (None, False)
    assert (cost.plays_priced, cost.plays_unpriced, cost.cost_usd) == (0, 2, 0.0)
    assert cost.attributed_plays == 1 and cost.attributed_cost_usd == 0.0


def test_cost_state_is_bounded(tmp_path):
    cost, _ = tracker(tmp_path, max_users=100, dedup_max=100)
    for user in range(1000):
        cost.on_list(str(user), sec(0, user), ["a+1990"])
        cost.on_watch(str(user), sec(0, user), "a+1990", 1)
    assert len(cost._lists) <= 100 and len(cost._seen) <= 100


def test_cost_matches_pipeline_cost_on_play_starts(tmp_path):
    """Pricing and attribution are W7's: fed only play starts, pipeline.cost.summarize gives
    the same totals."""
    from pipeline import cost as w7
    from pipeline.parsing import parse_line
    rng = random.Random(7)
    ids = ["a+1990", "b+1991", "c+1992", "nocost+1993"]
    lines = []
    for i in range(400):
        ts = i * 90.0
        user = str(rng.randint(1, 30))
        if rng.random() < 0.4:
            lines.append(rec_line(ts + sec(0), user, rng.sample(ids, 2)))
        else:
            lines.append(watch_line(ts + sec(0), user, rng.choice(ids)))
    movies = MovieTable(movies_file(tmp_path, MOVIES))
    cost = CostTracker(movies, dedup_ttl=1e12)           # W7 has no expiry
    cont = Continuous(movies=movies, cost=cost)
    feed(cont, lines)
    events = [parse_line(line) for line in lines]
    summary = w7.summarize(events, w7.load_license_costs(movies_file(tmp_path, MOVIES)))
    assert summary["plays"] == cost.plays_priced + cost.plays_unpriced
    assert summary["license"]["total_cost_usd"] == pytest.approx(cost.cost_usd, abs=1e-3)
    assert summary["license"]["attributed_plays"] == cost.attributed_plays


# ------------------------------------------------------------------- drift

def drift_feed(mon, rng, start, minutes, rating_weights, watch_genre_weights=None, per_minute=60):
    movies = [m["id"] for m in MOVIES[:3]]
    for m in range(minutes):
        for _ in range(per_minute):
            ts = start + m * 60 + rng.random() * 59
            kind = rng.random()
            if kind < 0.5:
                obs = Observation("watch", ts, user_id="1", movie_id=rng.choices(
                    movies, watch_genre_weights or [1, 1, 1])[0], minute=1)
            elif kind < 0.8:
                obs = Observation("rate", ts, rating=rng.choices(range(1, 11), rating_weights)[0],
                                  user_id="1", movie_id="a+1990")
            else:
                obs = Observation("recommendation", ts, status="200", user_id=str(rng.randint(1, 900000)),
                                  results=("a+1990",), latency_ms=100.0)
            mon.add(obs, ts)


def make_drift(tmp_path, state=None, checkpoint=1e9):
    movies = MovieTable(movies_file(tmp_path, MOVIES))
    return DriftMonitor(movies, state, baseline_seconds=3600, window_seconds=1800, min_samples=100,
                        checkpoint_seconds=checkpoint), movies


def test_same_distribution_is_not_flagged_and_a_shift_is(tmp_path):
    rng = random.Random(3)
    mon, _ = make_drift(tmp_path)
    flat = [1] * 10
    drift_feed(mon, rng, sec(0), 61, flat)
    assert mon.frozen
    drift_feed(mon, rng, sec(61), 30, flat)
    rows = mon.evaluate()
    assert {r["status"] for r in rows.values()} == {"ok"}
    assert rows["rating"]["total_variation"] < 0.1
    # now ratings collapse to 1 star and one movie dominates
    mon2, _ = make_drift(tmp_path)
    drift_feed(mon2, random.Random(3), sec(0), 61, flat)
    drift_feed(mon2, random.Random(4), sec(61), 30, [50] + [1] * 9, [20, 1, 1])
    rows = mon2.evaluate()
    assert rows["rating"]["status"] == "drift" and rows["rating"]["total_variation"] > 0.3
    assert rows["watched_genre"]["status"] == "drift"
    assert rows["event_type"]["status"] == "ok"


def test_no_scores_until_the_reference_is_frozen_and_samples_suffice(tmp_path):
    state = str(tmp_path / "ref.json")
    mon, movies = make_drift(tmp_path, state)
    drift_feed(mon, random.Random(1), sec(0), 10, [1] * 10)
    assert not mon.frozen and mon.evaluate() == {} and 0 < mon.progress() < 1
    drift_feed(mon, random.Random(1), sec(10), 52, [1] * 10)
    assert mon.frozen and mon.progress() == 1
    fresh = DriftMonitor(movies, state, baseline_seconds=3600)          # restart: empty window
    assert {r["status"] for r in fresh.evaluate().values()} == {"insufficient_data"}


def test_restart_keeps_the_frozen_reference(tmp_path):
    state = str(tmp_path / "ref.json")
    mon, movies = make_drift(tmp_path, state)
    drift_feed(mon, random.Random(1), sec(0), 61, [1] * 10)
    assert mon.frozen and mon.persisted
    ref = {f: dict(c) for f, c in mon.reference.items()}
    again = DriftMonitor(movies, state, baseline_seconds=3600)           # "restart"
    assert again.frozen and again.top_movies == mon.top_movies
    assert {f: dict(c) for f, c in again.reference.items()} == ref
    # events after the restart are compared against it, not added to it
    drift_feed(again, random.Random(2), sec(61), 5, [1] * 10)
    assert {f: dict(c) for f, c in again.reference.items()} == ref
    assert again.current()["event_type"]


def test_restart_resumes_a_half_built_reference(tmp_path):
    state = str(tmp_path / "ref.json")
    mon, movies = make_drift(tmp_path, state, checkpoint=0)    # checkpoint on every event
    drift_feed(mon, random.Random(1), sec(0), 30, [1] * 10, per_minute=5)
    assert not mon.frozen and json.load(open(state))["frozen"] is False
    again = DriftMonitor(movies, state, baseline_seconds=3600, checkpoint_seconds=0)
    assert not again.frozen and again.progress() == pytest.approx(mon.progress(), abs=0.02)
    drift_feed(again, random.Random(1), sec(30), 32, [1] * 10)
    assert again.frozen


def test_corrupt_state_starts_a_new_baseline(tmp_path):
    state = tmp_path / "ref.json"
    state.write_text("{not json")
    mon, _ = make_drift(tmp_path, str(state))
    assert not mon.frozen and mon.progress() == 0


def test_unwritable_state_is_reported_not_fatal(tmp_path):
    mon, _ = make_drift(tmp_path, str(tmp_path / "no-such-dir" / "ref.json"))
    drift_feed(mon, random.Random(1), sec(0), 61, [1] * 10)
    assert mon.frozen and not mon.persisted


def test_current_window_is_bounded_in_buckets(tmp_path):
    mon, _ = make_drift(tmp_path)
    drift_feed(mon, random.Random(1), sec(0), 61, [1] * 10)
    drift_feed(mon, random.Random(1), sec(61), 200, [1] * 10, per_minute=3)
    assert len(mon._buckets) <= 31


# -------------------------------------------------------- Recorder wiring

def test_recorder_publishes_the_new_metrics(tmp_path):
    from prometheus_client import REGISTRY
    def get(name, **labels):
        return REGISTRY.get_sample_value(name, labels)
    base = {k: get(*k[:1], **dict(k[1:])) or 0.0 for k in [
        ("team24_license_cost_usd_total",), ("team24_license_plays_total", ("priced", "true")),
        ("team24_license_plays_total", ("priced", "false")),
        ("team24_license_attributed_cost_usd_total",),
        ("team24_online_accuracy_eligible_requests_total",),
        ("team24_online_accuracy_hit_requests_total",)]}
    movies = MovieTable(movies_file(tmp_path, MOVIES))
    cont = Continuous(movies=movies, accuracy=OnlineAccuracy(min_eligible=1),
                      cost=CostTracker(movies), drift=DriftMonitor(movies))
    now = [sec(0)]
    rec = exporter.Recorder(clock=lambda: now[0], continuous=cont)
    for line in (rec_line(sec(0), 1, ["a+1990", "b+1991"]), watch_line(sec(1), 1, "b+1991"),
                 watch_line(sec(1), 2, "never+seen"), watch_line(sec(80), 3, "c+1992")):
        now[0] = max(now[0], classify(line).event_time)
        rec.record(classify(line))
    rec.publisher.gauges(force=True)
    d = lambda *k: (get(k[0], **dict(k[1:])) or 0.0) - base[k]
    assert d("team24_license_cost_usd_total") == pytest.approx(3.0)           # 2.5 + 0.5
    assert d("team24_license_plays_total", ("priced", "true")) == 2
    assert d("team24_license_plays_total", ("priced", "false")) == 1
    assert d("team24_license_attributed_cost_usd_total") == pytest.approx(2.5)
    assert d("team24_online_accuracy_eligible_requests_total") == 1
    assert d("team24_online_accuracy_hit_requests_total") == 1
    assert get("team24_online_accuracy", metric="hit_rate_60m") == 1.0
    assert get("team24_llm_tokens_total", model="none") == 0.0
