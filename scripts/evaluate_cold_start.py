"""Select cold-start settings on validation and evaluate the saved choice on test."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import sqlite3
import time

import numpy as np

from evaluation.eval_harness import ndcg_at_k
from models.cold_start import ColdStartRecommender, description


def training_counts(windows, movies):
    pairs = set()
    for window in windows:
        pairs.update(window["watches"])
        pairs.update(window["rated_pairs"])
    return Counter(movies[pair & 65535] for pair in pairs)


def cold_outcomes(history, window, movies):
    seen = set().union(*(w["seen"] for w in history))
    positive = set(window["ratings"])
    positive.update(p for p, minutes in window["watches"].items() if minutes >= 30)
    outcomes = defaultdict(set)
    for pair in positive:
        uid = pair >> 16
        if uid not in seen:
            outcomes[str(uid)].add(movies[pair & 65535])
    return dict(sorted(outcomes.items(), key=lambda row: int(row[0])))


def read_metadata(snapshot, users):
    path = snapshot / "metadata/cache.sqlite"
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    movies = [json.loads(row[0]) for row in db.execute("SELECT json FROM objects WHERE kind='movie' AND state='ok'")]
    profiles = {}
    for uid in users:
        row = db.execute("SELECT json FROM objects WHERE kind='user' AND id=? AND state='ok'", (uid,)).fetchone()
        if row:
            profiles[uid] = json.loads(row[0])
    db.close()
    return movies, profiles


def metrics(recs, relevant):
    hits = len(set(recs) & relevant)
    return [ndcg_at_k(recs, relevant, 20), hits / len(relevant), float(hits > 0)]


def confidence(delta, seed=24, runs=2000):
    if not len(delta):
        return None
    rng = np.random.default_rng(seed)
    means = [np.mean(delta[rng.integers(len(delta), size=len(delta))]) for _ in range(runs)]
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def settings_grid():
    settings = {"popularity": dict(weight=0., dislike_weight=0., use_titles=False, popularity_transform="log"),
                "raw_tfidf": None}
    for transform, weight, titles, dislike in itertools.product(["log", "linear"], [.1, .25, .5, 1., 2.], [False, True], [0., .5, 1.]):
        name = f"{transform}_w{weight:g}_titles{int(titles)}_dislike{dislike:g}"
        settings[name] = dict(weight=weight, dislike_weight=dislike, use_titles=titles, popularity_transform=transform)
    return settings


def evaluate(args):
    with (args.data / "windows.pkl").open("rb") as f:
        prepared = pickle.load(f)
    windows = prepared["windows"]
    index = 1 if args.phase == "validation" else 2
    outcomes = cold_outcomes(windows[:index], windows[index], prepared["movies"])
    counts = training_counts(windows[:index], prepared["movies"])
    movies, profiles = read_metadata(Path(prepared["manifest"]["source"]), outcomes)
    print(json.dumps({"phase": args.phase, "cold_users": len(outcomes), "training_items": len(counts)}), flush=True)
    start = time.perf_counter()
    model = ColdStartRecommender().fit(movies, counts)
    train_seconds = time.perf_counter() - start
    del prepared, windows
    if args.phase == "validation":
        settings = settings_grid()
    else:
        selection = json.loads((args.data / "selection.json").read_text())
        settings = {"popularity": settings_grid()["popularity"], "raw_tfidf": None,
                    "selected": selection["settings"]}
    n = len(outcomes)
    if not n:
        raise ValueError("No eligible cold users")
    rows = {name: np.zeros((n, 3)) for name in settings}
    changes = Counter()
    coverage = {name: set() for name in settings}
    segment = np.zeros(n, dtype=bool)
    recognized = np.zeros(n, dtype=bool)
    catalog = set(model.movie_ids)
    unavailable = sum(len(relevant - catalog) for relevant in outcomes.values())
    total_positive = sum(map(len, outcomes.values()))
    pop = model.rank(model.popularity())
    top_lists = {}
    last = time.monotonic()
    for i, (uid, relevant) in enumerate(outcomes.items()):
        profile = profiles.get(uid, {})
        likes = description(profile, "self_description_likes")
        segment[i] = bool(likes or description(profile, "self_description_dislikes"))
        components = model.components(profile)
        recognized[i] = any(np.any(c) for c in components)
        raw_content = (model.item_vectors @ model.vectorizer.transform([likes]).T).toarray().ravel()
        for name, config in settings.items():
            if name == "raw_tfidf":
                # Existing Model B cold path: 0.5 * likes TF-IDF + log popularity.
                recs = model.rank(model.popularity("log") + .5 * raw_content)
            elif name == "popularity":
                recs = pop
            else:
                gp, gn, tp, tn = components
                title_weight = .5 if config["use_titles"] else 0
                scores = model.popularity(config["popularity_transform"]) + config["weight"] * (
                    gp + title_weight * tp - config["dislike_weight"] * (gn + title_weight * tn))
                recs = model.rank(scores)
            rows[name][i] = metrics(recs, relevant)
            changes[name] += recs != pop
            coverage[name].update(recs)
            if args.phase == "test" and name == "selected":
                top_lists[uid] = recs
        if time.monotonic() - last > 25:
            print(json.dumps({"phase": args.phase, "users_evaluated": i+1}), flush=True)
            last = time.monotonic()

    summaries = {}
    for name, values in rows.items():
        summaries[name] = dict(zip(["ndcg@20", "recall@20", "hit@20"], values.mean(axis=0).tolist()))
        summaries[name].update(list_differs_from_popularity_fraction=changes[name]/n,
                               item_coverage=len(coverage[name]),
                               with_description_ndcg=float(values[segment, 0].mean()) if segment.any() else None,
                               without_description_ndcg=float(values[~segment, 0].mean()) if (~segment).any() else None)
    if args.phase == "validation":
        eligible = [name for name, config in settings.items() if config is not None]
        # Grid insertion order prefers smaller weights and no optional features on ties.
        winner = max(eligible, key=lambda name: summaries[name]["ndcg@20"])
        selection = dict(name=winner, settings=settings[winner], validation_ndcg=summaries[winner]["ndcg@20"],
                         selected_by="Maximum validation NDCG@20",
                         candidate_count=len(settings), windows=dict(validation_start="2026-09-23", test_start="2026-09-25"))
        (args.data / "selection.json").write_text(json.dumps(selection, indent=2))
    else:
        winner = "selected"
        model.weight = selection["settings"]["weight"]
        model.dislike_weight = selection["settings"]["dislike_weight"]
        model.use_titles = selection["settings"]["use_titles"]
        model.popularity_transform = selection["settings"]["popularity_transform"]
        model_path = args.data / "cold_start.pkl"
        model.save(model_path)
        # Time preference extraction, ranking, and cached profile access.
        latencies = []
        for uid in list(outcomes)[:1000]:
            start = time.perf_counter()
            recs = model.recommend(profiles.get(uid))
            latencies.append((time.perf_counter()-start)*1000)
            assert recs == top_lists[uid]
            assert len(recs) == 20 and len(set(recs)) == 20 and set(recs) <= catalog
        benchmark = dict(training_seconds=train_seconds, disk_bytes=model_path.stat().st_size,
                         latency_p50_ms=float(np.percentile(latencies, 50)), latency_p95_ms=float(np.percentile(latencies, 95)),
                         latency_p99_ms=float(np.percentile(latencies, 99)), requests=len(latencies),
                         scope="Local in-process inference, warm Python process")
        (args.data / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
        # Cache the three profile fields used at inference.
        with (args.data / "users.jsonl").open("w") as f:
            for uid, profile in profiles.items():
                f.write(json.dumps({key: profile.get(key) for key in ["user_id", "self_description_likes", "self_description_dislikes"]})+"\n")
    result = dict(phase=args.phase, users=n, with_description=int(segment.sum()), with_recognized_features=int(recognized.sum()),
                  catalog_size=len(catalog), positive_pairs=total_positive, positive_pairs_outside_catalog=unavailable,
                  selected=winner, candidates=summaries,
                  paired_ndcg_delta_vs_popularity=float((rows[winner][:,0]-rows["popularity"][:,0]).mean()),
                  paired_ndcg_delta_95pct_bootstrap=confidence(rows[winner][:,0]-rows["popularity"][:,0]),
                  source_preparation_sha256=hashlib.sha256((args.data / "preparation.json").read_bytes()).hexdigest(),
                  caveat="I use retrospective profiles and a separate snapshot from the team benchmark; validation intervals are exploratory.")
    (args.data / f"{args.phase}_results.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(args.data / f"{args.phase}_per_user.npz", users=np.array(list(outcomes)),
                        description=segment, **rows)
    print(json.dumps({k:v for k,v in result.items() if k != "candidates"}, indent=2), flush=True)
    print(json.dumps({"best": sorted(summaries.items(), key=lambda x: x[1]["ndcg@20"], reverse=True)[:5]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--phase", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    if (args.data / f"{args.phase}_results.json").exists():
        parser.error("Results already exist in this directory. Choose a new output directory.")
    evaluate(args)
