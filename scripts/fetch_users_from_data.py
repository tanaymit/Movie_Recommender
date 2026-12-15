#!/usr/bin/env python3
"""
Batch-fetch user profiles for exactly the users present in our collected data.

Unlike fetch_users.py (which sweeps a dense ID range), this reads the user IDs
observed in ratings.csv / watches.csv and fetches only those, which is what
Model B needs for its demographic and self-description cold-start features.

Thin wrapper around pipeline/fetch.py (`python -m pipeline fetch users --from-data`).

Usage:
    python3 scripts/fetch_users_from_data.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.fetch import main  # noqa: E402

if __name__ == "__main__":
    main(["users", "--from-data", "--pause", "0.05"])
