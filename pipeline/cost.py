"""
Online cost evaluation (W7): what our recommendations cost to serve.

    python -m pipeline cost [--num-messages N] [--window-hours H] [--output PATH]
    python -m pipeline cost --from-snapshot <movielog.jsonl.gz> ...

Two costs are reported:

  1. **Movie licensing.** The streaming service pays the rights holder
     `license_cost` (USD) every time a user plays a movie. We read plays from
     the Kafka stream and price them with `license_cost` from the Movie API.
  2. **LLM usage.** $0 today -- no component calls an LLM. The field is
     reported explicitly (rather than omitted) so that it stays visible, and
     `llm.note` records why it is zero. If an LLM is added for cold start,
     log tokens per call and fill in `llm.tokens` / `llm.cost_usd`.

The metric that matters for decisions is **attributed** cost: the licensing
spend on plays that plausibly came from our recommendations, as opposed to
plays the user would have started anyway. A play is attributed to us when the
movie appeared in the most recent recommendation list we served that user
before the play started.

That attribution is a heuristic, not ground truth -- the stream does not tell
us why a user pressed play. It is deliberately conservative in one direction
(a play is only ever attributed to the single most recent list, within a time
window) and generous in another (a user who was going to watch Shawshank
anyway still counts as attributed if Shawshank was in their list). The
reported number should be read as "spend we have influence over", not
"spend we caused".

Metric / data / operationalization, as the report needs it:

  1. Metric: total licensing cost (USD) over the window; attributed licensing
     cost; cost per 1,000 recommendation requests; mean cost per play; plus
     LLM tokens and cost.
  2. Data: `recommendation request` and `GET /data/m/<movie>/<minute>.mpg`
     events read from the team's Kafka topic, and the `license_cost` field of
     each movie from the Movie API (cached in <data>/raw/movies.jsonl).
  3. Operationalization: count one play per (user, movie, first minute
     segment seen); price it with that movie's license_cost; attribute it to
     us when the movie was in that user's most recent prior recommendation
     list within --window-hours. Sum over the snapshot.
"""

import argparse
import json
import math
import os
from collections import defaultdict

from pipeline import config
from pipeline.parsing import RecommendationEvent, WatchEvent, parse_line

# A play is only attributed to a recommendation list served within this many
# hours. Beyond that the list is stale and the link is not credible.
DEFAULT_WINDOW_HOURS = 24.0

# A watch event is counted as one "play" the first time we see this user
# watching this movie. Later minute segments of the same film are the same
# play and must not be charged again.
RESULTS_FILENAME = "online_cost.json"


# A per-play licence above this is not a price, it is corrupt data (and a few
# of them would overflow the float totals to inf).
MAX_LICENSE_COST_USD = 1_000_000.0


def _valid_cost(cost):
    """float(cost) if it is a finite, non-negative, plausible price, else None."""
    if isinstance(cost, bool) or not isinstance(cost, (int, float, str)):
        return None
    try:
        value = float(cost)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(value) or not 0 <= value <= MAX_LICENSE_COST_USD:
        return None
    return value


def load_license_costs(movies_path=None, stats=None):
    """
    movie_id -> license_cost (USD per play), from the cached Movie API data.

    Only finite, non-negative costs are kept ("NaN", "Infinity", -1000 and
    booleans are not prices). Movies whose cost is rejected are left out, so
    their plays are reported as unpriced rather than as $0 or NaN. Pass a dict
    as `stats` to receive {"loaded", "missing_cost", "invalid_cost"} counts.
    """
    movies_path = movies_path or config.raw_path("movies.jsonl")
    costs = {}
    counts = {"loaded": 0, "missing_cost": 0, "invalid_cost": 0}
    if os.path.exists(movies_path):
        with open(movies_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    movie = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(movie, dict):
                    continue
                movie_id = movie.get("id")
                if not movie_id:
                    continue
                cost = movie.get("license_cost")
                if cost is None:
                    # Movie metadata is incomplete for some titles; those plays
                    # are counted separately as unpriced rather than as $0.
                    counts["missing_cost"] += 1
                    continue
                value = _valid_cost(cost)
                if value is None:
                    counts["invalid_cost"] += 1
                    continue
                costs[str(movie_id)] = value
                counts["loaded"] += 1
    if stats is not None:
        stats.update(counts)
    return costs


def _hours_between(earlier, later):
    """Hours from one ISO timestamp to another, or None if either is unparseable."""
    from datetime import datetime
    try:
        return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds() / 3600.0
    except (TypeError, ValueError):
        return None


def summarize(events, license_costs, window_hours=DEFAULT_WINDOW_HOURS):
    """
    Price the plays in a parsed event stream.

    Args:
        events: iterable of parsed events, in stream order (oldest first).
        license_costs: movie_id -> USD per play.
        window_hours: a play counts as attributed only if the recommendation
            list that contained it was served within this many hours.

    Returns:
        dict with the cost summary (see module docstring).
    """
    # user -> (timestamp, set(movie ids)) for the most recent list we served.
    last_list = {}
    seen_plays = set()          # (user, movie) pairs already charged
    recommendation_requests = 0
    successful_requests = 0

    plays = attributed_plays = 0
    total_cost = attributed_cost = 0.0
    unpriced_plays = 0
    per_movie = defaultdict(lambda: {"plays": 0, "cost_usd": 0.0})

    for event in events:
        if isinstance(event, RecommendationEvent):
            recommendation_requests += 1
            if event.status == 200 and event.results:
                successful_requests += 1
                last_list[event.user_id] = (event.timestamp, set(event.results))
            continue

        if not isinstance(event, WatchEvent):
            continue

        key = (event.user_id, event.movie_id)
        if key in seen_plays:
            continue            # a later minute of a film already charged
        seen_plays.add(key)
        plays += 1

        cost = license_costs.get(event.movie_id)
        if cost is None:
            unpriced_plays += 1
        else:
            total_cost += cost
            per_movie[event.movie_id]["plays"] += 1
            per_movie[event.movie_id]["cost_usd"] += cost

        served = last_list.get(event.user_id)
        if served and event.movie_id in served[1]:
            elapsed = _hours_between(served[0], event.timestamp)
            if elapsed is not None and 0 <= elapsed <= window_hours:
                attributed_plays += 1
                if cost is not None:
                    attributed_cost += cost

    priced_plays = plays - unpriced_plays
    top = sorted(per_movie.items(), key=lambda kv: -kv[1]["cost_usd"])[:10]

    return {
        "window_hours": window_hours,
        "recommendation_requests": recommendation_requests,
        "successful_requests": successful_requests,
        "plays": plays,
        "priced_plays": priced_plays,
        "unpriced_plays": unpriced_plays,
        "license": {
            "total_cost_usd": round(total_cost, 4),
            "attributed_cost_usd": round(attributed_cost, 4),
            "attributed_plays": attributed_plays,
            "attributed_share_of_plays": round(attributed_plays / plays, 4) if plays else 0.0,
            "attributed_share_of_cost": round(attributed_cost / total_cost, 4) if total_cost else 0.0,
            "mean_cost_per_play_usd": round(total_cost / priced_plays, 6) if priced_plays else 0.0,
            "cost_per_1k_requests_usd": (
                round(1000.0 * total_cost / recommendation_requests, 4)
                if recommendation_requests else 0.0
            ),
            "attributed_cost_per_1k_requests_usd": (
                round(1000.0 * attributed_cost / recommendation_requests, 4)
                if recommendation_requests else 0.0
            ),
        },
        "llm": {
            "calls": 0,
            "tokens": 0,
            "cost_usd": 0.0,
            "note": (
                "No component calls an LLM. Cold start uses TF-IDF over the "
                "user's self-description (models/cold_start.py), so there is no "
                "token spend. If an LLM is introduced, log tokens per call here."
            ),
        },
        "top_movies_by_cost": [
            {"movie_id": movie_id, "plays": v["plays"], "cost_usd": round(v["cost_usd"], 4)}
            for movie_id, v in top
        ],
    }


def read_events(num_messages, bootstrap=None, topic=None):
    """Read the most recent `num_messages` from Kafka and parse them."""
    from kafka import KafkaConsumer, TopicPartition

    bootstrap = bootstrap or config.kafka_bootstrap()
    topic = topic or config.kafka_topic()

    consumer = KafkaConsumer(
        bootstrap_servers=bootstrap,
        consumer_timeout_ms=15000,
        value_deserializer=lambda m: m.decode("utf-8", errors="replace"),
    )
    partitions = consumer.partitions_for_topic(topic)
    if not partitions:
        consumer.close()
        raise SystemExit(f"Kafka topic {topic!r} not found at {bootstrap}")

    tps = [TopicPartition(topic, p) for p in partitions]
    consumer.assign(tps)
    end_offsets = consumer.end_offsets(tps)
    per_partition = max(1, num_messages // len(tps))
    for tp in tps:
        consumer.seek(tp, max(0, end_offsets[tp] - per_partition))

    events = []
    read = 0
    for message in consumer:
        read += 1
        event = parse_line(message.value)
        if event is not None:
            events.append(event)
        if read >= num_messages:
            break
    consumer.close()

    # Partitions interleave, so order by timestamp before attributing plays to
    # the list that preceded them.
    events.sort(key=lambda e: e.timestamp)
    return events


def read_events_from_snapshot(paths):
    """
    Parse events from frozen movielog snapshots written by `pipeline telemetry`.

    Using a snapshot instead of a live Kafka read makes the cost number
    reproducible (the same file gives the same answer) and lets anyone rerun
    the evaluation without access to the Kafka tunnel.
    """
    try:
        from pipeline.snapshot import log_lines
    except ImportError:          # pragma: no cover - snapshot support lands with W6
        raise SystemExit(
            "--from-snapshot needs pipeline/snapshot.py, which arrives with the W6 "
            "telemetry work. Use --num-messages to read Kafka directly until then.")

    events = []
    for line in log_lines(paths):
        event = parse_line(line)
        if event is not None:
            events.append(event)
    events.sort(key=lambda e: e.timestamp)
    return events


def evaluate_cost(num_messages=2_000_000, window_hours=DEFAULT_WINDOW_HOURS,
                  output=None, movies_path=None, snapshots=None):
    cost_stats = {}
    license_costs = load_license_costs(movies_path, stats=cost_stats)
    if cost_stats.get("invalid_cost"):
        print(f"WARNING: {cost_stats['invalid_cost']:,} movie(s) have a non-finite, negative or "
              "implausible license_cost; their plays are counted as unpriced.")
    if not license_costs:
        print(f"WARNING: no license costs found in {movies_path or config.raw_path('movies.jsonl')}; "
              "run `python -m pipeline fetch movies --from-data` first. "
              "Plays will all be counted as unpriced.")

    if snapshots:
        print(f"Reading frozen snapshot(s): {', '.join(snapshots)}")
        events = read_events_from_snapshot(snapshots)
    else:
        print(f"Reading up to {num_messages:,} messages from Kafka...")
        events = read_events(num_messages)
    print(f"Parsed {len(events):,} events")

    summary = summarize(events, license_costs, window_hours=window_hours)
    summary["license_cost_inputs"] = {**cost_stats, "max_accepted_usd": MAX_LICENSE_COST_USD}
    if events:
        summary["snapshot"] = {"from": events[0].timestamp, "to": events[-1].timestamp}
        if snapshots:
            summary["snapshot"]["sources"] = list(snapshots)
        else:
            summary["snapshot"]["messages_requested"] = num_messages

    output = output or os.path.join(config.output_results_dir(), RESULTS_FILENAME)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    lic = summary["license"]
    print()
    print(f"Recommendation requests : {summary['recommendation_requests']:,} "
          f"({summary['successful_requests']:,} with a 200 and a list)")
    print(f"Plays                   : {summary['plays']:,} "
          f"({summary['unpriced_plays']:,} with no license_cost in the movie data)")
    print(f"Total licensing cost    : ${lic['total_cost_usd']:,.2f}")
    print(f"Attributed to us        : ${lic['attributed_cost_usd']:,.2f} "
          f"({lic['attributed_share_of_cost']:.1%} of spend, "
          f"{lic['attributed_plays']:,} plays)")
    print(f"Mean cost per play      : ${lic['mean_cost_per_play_usd']:.4f}")
    print(f"Cost per 1k requests    : ${lic['cost_per_1k_requests_usd']:,.2f} "
          f"(attributed ${lic['attributed_cost_per_1k_requests_usd']:,.2f})")
    print(f"LLM cost                : ${summary['llm']['cost_usd']:.2f} "
          f"({summary['llm']['tokens']:,} tokens)")
    print(f"\nSaved {output}")
    return summary


def add_arguments(parser):
    parser.add_argument("--num-messages", type=int, default=2_000_000,
                        help="Kafka messages to read from the end of the stream")
    parser.add_argument("--window-hours", type=float, default=DEFAULT_WINDOW_HOURS,
                        help="A play counts as attributed only within this long after the list")
    parser.add_argument("--from-snapshot", nargs="+", default=None, metavar="PATH",
                        help="Frozen movielog snapshot(s) from `pipeline telemetry` "
                             "instead of a live Kafka read (reproducible, no tunnel needed)")
    parser.add_argument("--output", default=None,
                        help=f"Default: <results dir>/{RESULTS_FILENAME}")


def run(args):
    return evaluate_cost(num_messages=args.num_messages, window_hours=args.window_hours,
                         output=args.output, snapshots=args.from_snapshot)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Online cost evaluation (licensing + LLM)")
    add_arguments(parser)
    args = parser.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
