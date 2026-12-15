"""
Profiles step: users.jsonl -> a compact, read-only SQLite file of cold-start
profiles that serving looks up before it ever calls the User API.

    python -m pipeline profiles-db [--users PATH] [--out PATH]

Defaults: --users <data>/raw/users.jsonl, --out <data>/models/profiles.sqlite.
The promote step builds the same file into each serving bundle
(<bundle>/profiles.sqlite) when a users.jsonl is available.

Table: profiles(user_id TEXT PRIMARY KEY, likes TEXT, dislikes TEXT) WITHOUT
ROWID. Descriptions are cleaned and capped exactly as serving cleans an API
response (serving.user_profiles.clean_profile, MAX_DESCRIPTION_CHARS), and
records failing pipeline.validation.user_record are skipped. The file is
written next to --out and renamed into place, so a reader never sees a
partial file.
"""

import argparse
import json
import os
import sqlite3

from pipeline import config


def clean_age(value):
    """The age as an int if it is a plausible one (0-120), else None."""
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 120:
        return value
    return None


def build_profiles_db(users_path, out_path):
    """Returns {"loaded", "skipped", "bytes"}. Raises FileNotFoundError without users_path."""
    from serving.user_profiles import clean_profile   # Lazy: pulls in prometheus_client.
    if not os.path.isfile(users_path):
        raise FileNotFoundError(f"No users file at {users_path}")
    tmp = f"{out_path}.tmp-{os.getpid()}"
    if os.path.lexists(tmp):
        os.remove(tmp)
    loaded = skipped = 0
    conn = sqlite3.connect(tmp)
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        # age: the User API's age (int 0-120, else NULL), for the serving age filter
        # (serving/safety.py). Readers that only select likes/dislikes are unaffected.
        conn.execute("CREATE TABLE profiles (user_id TEXT PRIMARY KEY, likes TEXT, dislikes TEXT, "
                     "age INTEGER) WITHOUT ROWID")
        batch = []
        with open(users_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    row = row.get("data", row)   # Also accepts downloaded wrapper rows.
                    profile = clean_profile(row["user_id"], row)
                except (ValueError, KeyError, AttributeError, TypeError):
                    profile = None
                if profile is None:
                    skipped += 1
                    continue
                batch.append((profile["user_id"], profile["self_description_likes"],
                              profile["self_description_dislikes"], clean_age(row.get("age"))))
                loaded += 1
                if len(batch) >= 10000:
                    conn.executemany("INSERT OR REPLACE INTO profiles VALUES (?, ?, ?, ?)", batch)
                    batch = []
        conn.executemany("INSERT OR REPLACE INTO profiles VALUES (?, ?, ?, ?)", batch)
        conn.commit()
        loaded = conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
        conn.execute("VACUUM")
    except BaseException:
        conn.close()
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    conn.close()
    os.chmod(tmp, 0o644)
    os.replace(tmp, out_path)
    return {"loaded": loaded, "skipped": skipped, "bytes": os.path.getsize(out_path)}


def add_arguments(parser):
    parser.add_argument("--users", default=None, help="Default: <data>/raw/users.jsonl")
    parser.add_argument("--out", default=None, help="Default: <data>/models/profiles.sqlite")


def run(args):
    users = args.users or config.raw_path("users.jsonl")
    out = args.out or os.path.join(config.models_dir(), "profiles.sqlite")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    result = build_profiles_db(users, out)
    print(f"Wrote {result['loaded']} profiles ({result['skipped']} skipped, "
          f"{result['bytes'] / 1e6:.1f} MB) -> {out}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the preloaded profiles SQLite file")
    add_arguments(parser)
    run(parser.parse_args(argv))
