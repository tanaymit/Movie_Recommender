#!/usr/bin/env python3
"""
Batch-fetch movie metadata from the course API into <data>/raw/movies.jsonl.

Thin wrapper around pipeline/fetch.py (`python -m pipeline fetch movies`).
The API base URL comes from TEAM24_API_URL (pipeline/config.py).

Usage:
    python3 scripts/fetch_movies.py --from-ratings     # get IDs from collected data
    python3 scripts/fetch_movies.py --movie-ids "the+shining+1980,pulp+fiction+1994"

NOTE: Movie IDs are strings like "the+shining+1980", not integers.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.fetch import main  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch movie metadata from API")
    parser.add_argument("--from-ratings", action="store_true",
                        help="Get movie IDs from ratings.csv and watches.csv")
    parser.add_argument("--movie-ids", type=str, default=None,
                        help="Comma-separated list of movie IDs to fetch")
    args = parser.parse_args()
    if args.from_ratings:
        main(["movies", "--from-data"])
    elif args.movie_ids:
        main(["movies", "--ids", args.movie_ids])
    else:
        parser.error("Specify --from-ratings or --movie-ids")
