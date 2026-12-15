#!/usr/bin/env python3
"""
Security audit (M4): injected events for movies that do not exist.

Two measurements:

  stream    from the raw window (raw/watches.csv, raw/ratings.csv) against the catalog
            (raw/movies.jsonl): unknown-movie events per day, split into random strings
            and title-like IDs (typo-squats of real titles), how many users carry them and
            how concentrated they are (an attacker account would carry many).
  training  for a processed split (train_data.pkl / test_data.pkl): how many training
            pairs and test ratings point to movies outside the catalog. Run it on the split
            of the last unfiltered retrain ("before") and on the first filtered one
            ("after"); the processed directory is overwritten by every retrain, so save the
            JSON when you run it.

    python3 evaluation/security_audit.py stream --raw ~/team24-data/raw \\
        --out evaluation/results/m4/security/stream.json
    python3 evaluation/security_audit.py training --processed ~/team24-data/processed \\
        --movies ~/team24-data/raw/movies.jsonl --label before \\
        --out evaluation/results/m4/security/training_before.json
    python3 evaluation/security_audit.py figure --stream ...stream.json \\
        --before ...training_before.json --after ...training_after.json --out docs/m4/figures/security.svg
"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.catalog_guard import catalog_ids  # noqa: E402
from pipeline.fetch import plausible_movie_id  # noqa: E402

PROBE_USERS = {"120934"}


def stream(raw_dir):
    catalog = catalog_ids(os.path.join(raw_dir, "movies.jsonl"))
    days, kinds = Counter(), Counter()
    per_user, junk_user = Counter(), Counter()
    rows = {}
    for name in ("watches.csv", "ratings.csv"):
        total = junk = 0
        with open(os.path.join(raw_dir, name)) as f:
            next(f)
            for line in f:
                p = line.split(",")
                if len(p) < 3 or p[1] in PROBE_USERS:
                    continue
                total += 1
                if name == "watches.csv":
                    per_user[p[1]] += 1
                if p[2] not in catalog:
                    junk += 1
                    if name == "watches.csv":
                        junk_user[p[1]] += 1
                        days[p[0][:10]] += 1
                        kinds["random_string" if not plausible_movie_id(p[2]) else "title_like"] += 1
        rows[name] = {"rows": total, "unknown_movie_rows": junk}
    shares = [junk_user[u] / per_user[u] for u in junk_user]
    return {"catalog_size": len(catalog), "rows": rows, "watch_kinds": dict(kinds),
            "watch_unknown_per_day": dict(sorted(days.items())),
            "users": {"with_unknown": len(junk_user), "total": len(per_user),
                      "unknown_rows_per_user": dict(sorted(Counter(min(c, 10) for c in junk_user.values()).items())),
                      "majority_unknown": sum(s > 0.5 for s in shares)}}


def training(processed_dir, movies_path, label):
    catalog = catalog_ids(movies_path)
    out = {"label": label, "catalog_size": len(catalog)}
    meta_path = os.path.join(processed_dir, "split_meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        out["split_cutoff"] = meta.get("cutoff_time")
        out["catalog_filter"] = meta.get("catalog_filter") or {"enabled": False, "reason": "not recorded"}
    for part in ("train", "test"):
        with open(os.path.join(processed_dir, f"{part}_data.pkl"), "rb") as f:
            data = pickle.load(f)
        for key in ("ratings", "watches"):
            rs = data.get(key, [])
            bad = sum(1 for r in rs if str(r[1]) not in catalog)
            out[f"{part}_{key}"] = {"rows": len(rs), "unknown_movie_rows": bad,
                                    "share": bad / len(rs) if rs else None}
    return out


def figure(stream_res, before, after):
    W, H = 760, 320
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica,Arial,sans-serif" font-size="12">', f'<rect width="{W}" height="{H}" fill="#fff"/>']

    def text(x, y, s, size=12, anchor="middle", weight="normal", fill="#222"):
        s = str(s).replace("&", "&amp;").replace("<", "&lt;")
        o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" fill="{fill}">{s}</text>')

    days = stream_res["watch_unknown_per_day"]
    x0, w, h, top = 30, 330, 200, 60
    text(x0 + w / 2, 26, "Injected watch events per day", 14, weight="bold")
    text(x0 + w / 2, 44, "movie IDs not in the catalog (raw window)", 11, fill="#555")
    mx = max(days.values()) if days else 1
    bw = w / max(len(days), 1)
    for i, (d, v) in enumerate(days.items()):
        bh = h * v / mx
        o.append(f'<rect x="{x0 + i * bw + 3:.1f}" y="{top + h - bh:.1f}" width="{bw - 6:.1f}" '
                 f'height="{bh:.1f}" fill="#c0392b"/>')
        text(x0 + i * bw + bw / 2, top + h - bh - 4, f"{v / 1000:.0f}k", 10)
        text(x0 + i * bw + bw / 2, top + h + 14, d[5:], 10)

    x0 = 420
    text(x0 + 150, 26, "Training watch pairs with unknown movies", 14, weight="bold")
    text(x0 + 150, 44, "share of the split's training watch pairs", 11, fill="#555")
    vals = [("before", before), ("after", after)]
    for i, (lab, res) in enumerate(vals):
        if not res:
            continue
        v = res["train_watches"]["share"] or 0
        bh = h * min(v / 0.08, 1)
        x = x0 + 40 + i * 130
        o.append(f'<rect x="{x}" y="{top + h - bh:.1f}" width="80" height="{bh:.1f}" '
                 f'fill="{"#9aa5b1" if lab == "before" else "#2f6db5"}"/>')
        text(x + 40, top + h - bh - 4, f"{v:.1%}", 11)
        text(x + 40, top + h + 14, f"{lab} ({res.get('split_cutoff', '')[:10]})", 10)
    o.append(f'<line x1="{x0}" y1="{top + h}" x2="{x0 + 300}" y2="{top + h}" stroke="#444"/>')
    o.append("</svg>")
    return "\n".join(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stream")
    s.add_argument("--raw", required=True)
    s.add_argument("--out", required=True)
    t = sub.add_parser("training")
    t.add_argument("--processed", required=True)
    t.add_argument("--movies", required=True)
    t.add_argument("--label", required=True)
    t.add_argument("--out", required=True)
    g = sub.add_parser("figure")
    g.add_argument("--stream", required=True)
    g.add_argument("--before", required=True)
    g.add_argument("--after")
    g.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.cmd == "figure":
        load = lambda p: json.load(open(p)) if p else None  # noqa: E731
        with open(a.out, "w") as f:
            f.write(figure(load(a.stream), load(a.before), load(a.after)))
        print(f"Saved {a.out}")
        return
    res = stream(a.raw) if a.cmd == "stream" else training(a.processed, a.movies, a.label)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "watch_unknown_per_day"}, indent=1)[:1500])
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
