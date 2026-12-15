#!/usr/bin/env python3
"""
Batch-fetch user profiles for a dense ID range into <data>/raw/users.jsonl.

Thin wrapper around pipeline/fetch.py (`python -m pipeline fetch users --max-id N`).

Usage:
    python3 scripts/fetch_users.py                    # default: users 1-260000
    python3 scripts/fetch_users.py --max-id 10000     # smaller range for testing
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.fetch import main  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch user profiles from API")
    parser.add_argument("--max-id", type=int, default=260000,
                        help="Maximum user ID to fetch (default: 260000)")
    args = parser.parse_args()
    main(["users", "--max-id", str(args.max_id)])
