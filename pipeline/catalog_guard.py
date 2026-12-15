"""
Catalog guard (M4 security): events for movies that are not in the catalog never reach
training or evaluation.

The attack. Since 2026-11-25 the public event stream carries about 43,000 watch events a
day for movie IDs that do not exist: random strings ("AU0ItcbwV4ZtdJkKiG", 86 %) and
misspelled copies of popular titles ("the+shawshank+reidemption+1994", 14 %). They are
spread thinly over real users (242k users, 1-7 such rows each, never a majority of a user's
activity), so per-user rate limits or account bans cannot catch them. On 2026-12-02 they
were 1.7 % of raw watch rows but 6.7 % of training watch pairs (each junk ID forms its own
pair), and 87 test ratings: items the model can never recommend, which deflate offline
evaluation and bloat the model (every seen-set carries them). Typo-squats of popular titles
are a catalog-pollution / poisoning attempt on the recommendation model.

The defence: keep an event only if its movie ID is in the catalog fetched from the course
Movie API (<data>/raw/movies.jsonl, refreshed by the retrain's fetch step before the
split). Applied in pipeline.split.load_raw, the reader of every training and evaluation
path, so train/test data, popularity, the cold-start model and the offline gate are built
from catalog movies only. A real new movie is fetched before the split, so it is kept.

Recorded in split_meta.json under "catalog_filter" (and from there in every bundle's
provenance), copied by the retrain to updates/<stamp>/catalog_filter.json.

TEAM24_CATALOG_FILTER=0 turns it off. Without a catalog file the filter is skipped (and
says so) rather than dropping everything.
"""

import hashlib
import json
import os

FILTER_VERSION = "catalog-1"


def enabled():
    return os.environ.get("TEAM24_CATALOG_FILTER", "1") != "0"


def catalog_ids(movies_path):
    """Movie IDs in movies.jsonl (one JSON record per line, key "id")."""
    ids = set()
    with open(movies_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("id"):
                ids.add(str(rec["id"]))
    return ids


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exclude_unknown_movies(frames, movies_path):
    """
    Drop rows whose movie_id is not in the catalog from each DataFrame in frames
    ({name: df with movie_id and user_id}). Returns (frames, info).
    """
    if not enabled():
        return frames, {"enabled": False, "version": FILTER_VERSION, "reason": "TEAM24_CATALOG_FILTER=0"}
    if not os.path.exists(movies_path):
        print(f"WARNING: catalog filter skipped: no catalog at {movies_path}")
        return frames, {"enabled": False, "version": FILTER_VERSION, "reason": f"no catalog at {movies_path}"}
    from pipeline.fetch import plausible_movie_id
    catalog = catalog_ids(movies_path)
    out, rows, unknown_ids, users = {}, {}, set(), set()
    for name, df in frames.items():
        mids = df["movie_id"].astype(str)
        drop = ~mids.isin(catalog)
        rows[name] = {"before": int(len(df)), "removed": int(drop.sum())}
        unknown_ids.update(mids[drop].unique())
        users.update(df["user_id"].astype(str)[drop].unique())
        out[name] = df[~drop]
    implausible = sum(1 for m in unknown_ids if not plausible_movie_id(m))
    info = {
        "enabled": True,
        "version": FILTER_VERSION,
        "rule": "keep an event only if its movie_id is in the catalog (raw/movies.jsonl)",
        "catalog_file_sha256": _sha256(movies_path),
        "catalog_size": len(catalog),
        "unknown_movie_ids": len(unknown_ids),
        "unknown_random_strings": implausible,
        "unknown_title_like": len(unknown_ids) - implausible,
        "users_with_unknown_movies": len(users),
        "rows": rows,
    }
    print(f"Catalog filter: removed {len(unknown_ids):,} unknown movie IDs ({implausible:,} random "
          f"strings, {len(unknown_ids) - implausible:,} title-like) from {len(users):,} users; "
          + ", ".join(f"{n} {r['removed']:,} of {r['before']:,} rows" for n, r in rows.items()))
    return out, info
