"""
Restricted-movie list for the serving age filter (serving/safety.py).

    python -m pipeline safety-list            # <data>/raw/movies.jsonl -> <profiles dir>/restricted_movies.json

Writes {"movies": {movie_id: "R" | "NC-17"}, "counts": {...}, "generated_at": ...}: every
movie whose most restrictive US certification has an age limit. The file sits next to
profiles.sqlite, which the app already mounts read-only; the retrain refreshes it after
fetching new movies. Replaced atomically.
"""
import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone

from pipeline import config
from serving.safety import MIN_AGE, us_certification


def build(movies_path):
    restricted, counts = {}, Counter()
    with open(movies_path) as f:
        for line in f:
            try:
                movie = json.loads(line)
            except ValueError:
                counts["bad_lines"] += 1
                continue
            if not isinstance(movie, dict) or not movie.get("id"):
                continue
            cert = us_certification(movie)
            counts[cert or "none"] += 1
            if cert in MIN_AGE:
                restricted[str(movie["id"])] = cert
    return restricted, dict(counts)


def write(restricted, counts, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = f"{out}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump({"movies": restricted, "counts": counts,
                   "rule": {c: f"under {a}" for c, a in MIN_AGE.items()},
                   "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, f)
    os.chmod(tmp, 0o644)
    os.replace(tmp, out)


def add_arguments(parser):
    parser.add_argument("--movies", default=None, help="Default: <data>/raw/movies.jsonl")
    parser.add_argument("--out", default=None,
                        help="Default: <profiles dir>/restricted_movies.json ($TEAM24_PROFILES_DIR "
                             "or <data>/profiles)")


def run(args):
    from pipeline.profiles_refresh import default_dir
    movies = args.movies or config.raw_path("movies.jsonl")
    out = args.out or os.path.join(default_dir(), "restricted_movies.json")
    restricted, counts = build(movies)
    write(restricted, counts, out)
    print(f"Wrote {len(restricted):,} restricted movies ({counts}) -> {out}")
    return restricted


def main(argv=None):
    parser = argparse.ArgumentParser(description="Restricted-movie list for the age filter")
    add_arguments(parser)
    run(parser.parse_args(argv))
