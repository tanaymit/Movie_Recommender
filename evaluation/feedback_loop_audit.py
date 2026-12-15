#!/usr/bin/env python3
"""
Feedback-loop audit (M4): is the popularity loop observable in our telemetry?

The loop: we recommend popular movies -> users watch them because we recommended them ->
those watches raise the movies' popularity in the next training run -> we recommend them
even more. Three measurements:

  attribution   Over a window, the share of (user, movie) watch pairs that started within
                60 minutes after we recommended that movie to that user. Those watches feed
                Model B's popularity prior although we caused them. Reported overall and for
                the 20 most popular titles (where the loop concentrates).
  e3            E3 (live 12-02 19:53 -> 12-04 01:30 UTC) randomised exposure: the
                "diversified" arm keeps each user's top 3 and spreads the rest. If what we
                recommend drives what people watch, the diversified arm's plays should spread
                over more titles. Compares the arms' plays (concentration on the top-20
                titles, distinct titles per 1,000 plays) and Hit@20.
  tuning        The tuned popularity weight per daily retrain (updates/*/summary.json): the
                tuning loop (validation data shaped by our own recommendations rewards a
                higher popularity weight).

Youth data rule: minors and users of unknown age are excluded (no evaluation on their data).
Our probe user 120934 is excluded. Only catalog movies count (injected IDs are not plays).

    python3 evaluation/feedback_loop_audit.py --request-log /path/to/shared-data/request-log \\
        --raw ~/team24-data/raw --users ~/team24-data/raw/users.jsonl --updates ~/team24-data/updates \\
        --start 2026-11-27T11:30:00 --end 2026-12-03T10:30:00 \\
        --e3-start 2026-12-03T00:53:48 --e3-end 2026-12-03T10:30:00 \\
        --out evaluation/results/m4/feedback/feedback_audit.json --out-svg docs/m4/figures/feedback_loop.svg
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.catalog_guard import catalog_ids  # noqa: E402

WINDOW_S = 3600
PROBE = {"120934"}


def ts(s):
    """Naive UTC datetime from an ISO string (offset and fraction dropped: all our times are UTC)."""
    return datetime.fromisoformat(s.replace("Z", "")[:19])


def epoch(dt):
    """Seconds since 1970 for a naive UTC datetime (datetime.timestamp() would assume local time)."""
    return int((dt - datetime(1970, 1, 1)).total_seconds())


def adults(users_path):
    out = set()
    with open(users_path) as f:
        for line in f:
            try:
                u = json.loads(line)
            except ValueError:
                continue
            a = u.get("age")
            if isinstance(a, int) and not isinstance(a, bool) and a >= 18:
                out.add(str(u["user_id"]))
    return out


def first_watches(raw_dir, start, end, keep_users, catalog):
    """{user: {movie: first watch epoch seconds}} for adults, catalog movies, [start, end + 1 h)."""
    by_user = defaultdict(dict)
    hi = end + timedelta(seconds=WINDOW_S)
    for chunk in pd.read_csv(os.path.join(raw_dir, "watches.csv"), usecols=["timestamp", "user_id", "movie_id"],
                             dtype={"user_id": str, "movie_id": str}, chunksize=2_000_000):
        t = pd.to_datetime(chunk["timestamp"], errors="coerce")
        m = (t >= start) & (t < hi) & chunk["user_id"].isin(keep_users) & chunk["movie_id"].isin(catalog)
        sub = pd.DataFrame({"u": chunk["user_id"][m], "m": chunk["movie_id"][m],
                            # resolution-independent (pandas may parse at ns or us)
                            "t": (t[m] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)})
        for (u, mv), tt in sub.groupby(["u", "m"])["t"].min().items():
            d = by_user[u]
            if mv not in d or tt < d[mv]:
                d[mv] = int(tt)
    return by_user


def requests(log_dir, start, end):
    days = {(start + timedelta(days=i)).strftime("%Y%m%d") for i in range((end - start).days + 2)}
    for path in sorted(glob.glob(os.path.join(log_dir, "requests-*.jsonl"))):
        if os.path.basename(path).split("-")[1] not in days:
            continue
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    t = ts(r["ts"])
                except (ValueError, KeyError):
                    continue
                if start <= t < end and r.get("route") != "invalid" and str(r.get("user_id")) not in PROBE:
                    yield str(r["user_id"]), epoch(t), r.get("recs") or [], r.get("variant")


def attribution(log_dir, watches, start, end):
    attributed = set()
    for u, t, recs, _ in requests(log_dir, start, end):
        d = watches.get(u)
        if not d:
            continue
        for m in recs:
            w = d.get(m)
            if w is not None and 0 < w - t <= WINDOW_S:
                attributed.add((u, m))
    s, e = epoch(start), epoch(end)
    pairs = [(u, m) for u, d in watches.items() for m, w in d.items() if s <= w < e]
    pop = Counter(m for _, m in pairs)
    top20 = [m for m, _ in pop.most_common(20)]
    top_pairs = [(u, m) for u, m in pairs if m in set(top20)]
    att_pop = Counter(m for u, m in pairs if (u, m) in attributed)
    return {
        "watch_pairs": len(pairs),
        "attributed_pairs": sum(1 for p in pairs if p in attributed),
        "attributed_share": sum(1 for p in pairs if p in attributed) / len(pairs) if pairs else None,
        "top20_titles": top20,
        "top20_watch_pairs": len(top_pairs),
        "top20_attributed_share": (sum(1 for p in top_pairs if p in attributed) / len(top_pairs)) if top_pairs else None,
        "rest_attributed_share": ((sum(1 for p in pairs if p in attributed) - sum(1 for p in top_pairs if p in attributed))
                                  / (len(pairs) - len(top_pairs))) if len(pairs) > len(top_pairs) else None,
        "per_title_top20": [{"movie": m, "pairs": pop[m], "attributed": att_pop[m],
                             "attributed_share": att_pop[m] / pop[m]} for m in top20],
    }


def e3(log_dir, watches, start, end):
    """Per arm: plays after each request (60 min), concentration, distinct titles, Hit@20."""
    arm_users = defaultdict(set)
    reqs = defaultdict(int)
    hits = defaultdict(int)
    rec_count = Counter()
    for u, t, recs, v in requests(log_dir, start, end):
        if v not in ("control", "diversified"):
            continue
        arm_users[v].add(u)
        reqs[v] += 1
        rec_count.update(recs)
        d = watches.get(u, {})
        hits[v] += any(m in d and 0 < d[m] - t <= WINDOW_S for m in recs)
    top20_rec = {m for m, _ in rec_count.most_common(20)}
    out = {"top20_most_recommended": sorted(top20_rec)}
    s, e = epoch(start), epoch(end)
    for v, users in arm_users.items():
        plays = [m for u in users for m, w in watches.get(u, {}).items() if s <= w < e]
        n = len(plays)
        out[v] = {"users": len(users), "requests": reqs[v],
                  "hit_at_20": hits[v] / reqs[v] if reqs[v] else None,
                  "plays": n,
                  "plays_on_top20_recommended": sum(m in top20_rec for m in plays),
                  "top20_share_of_plays": (sum(m in top20_rec for m in plays) / n) if n else None,
                  "distinct_titles": len(set(plays)),
                  "distinct_titles_per_1000_plays": (1000 * len(set(plays)) / n) if n else None}
    return out


def tuning(updates_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(updates_dir, "2026*T*"))):
        try:
            s = json.load(open(os.path.join(d, "summary.json")))
        except (OSError, ValueError):
            continue
        rows.append({"run": os.path.basename(d), "pop_weight": s.get("pop_weight"),
                     "source": s.get("pop_weight_source"), "status": s.get("status")})
    return rows


def svg(res):
    W, H = 900, 330
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica,Arial,sans-serif" font-size="12">', f'<rect width="{W}" height="{H}" fill="#fff"/>']

    def text(x, y, s, size=12, anchor="middle", weight="normal", fill="#222"):
        s = str(s).replace("&", "&amp;").replace("<", "&lt;")
        o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{s}</text>')

    def bars(x0, title, note, items, ymax, fmt, colors):
        w, h, top = 260, 190, 66
        text(x0 + w / 2, 26, title, 14, weight="bold")
        text(x0 + w / 2, 44, note, 11, fill="#555")
        o.append(f'<line x1="{x0}" y1="{top + h}" x2="{x0 + w}" y2="{top + h}" stroke="#444"/>')
        gw = w / len(items)
        for i, (lab, v) in enumerate(items):
            if v is None:
                continue
            bh = h * min(v / ymax, 1)
            x = x0 + i * gw + gw * 0.2
            o.append(f'<rect x="{x:.1f}" y="{top + h - bh:.1f}" width="{gw * 0.6:.1f}" height="{bh:.1f}" fill="{colors[i % len(colors)]}"/>')
            text(x + gw * 0.3, top + h - bh - 4, fmt(v), 11)
            text(x0 + i * gw + gw / 2, top + h + 16, lab, 11)

    a = res["attribution"]
    bars(20, "Watches we caused", "share started <=60 min after we recommended the title",
         [("top-20 titles", a["top20_attributed_share"]), ("other titles", a["rest_attributed_share"])],
         1.0, lambda v: f"{v:.0%}", ["#c0392b", "#9aa5b1"])
    e = res["e3"]
    bars(320, "E3: share of plays on top-20 titles", "randomised arms (adults)",
         [("control", (e.get("control") or {}).get("top20_share_of_plays")),
          ("diversified", (e.get("diversified") or {}).get("top20_share_of_plays"))],
         1.0, lambda v: f"{v:.1%}", ["#9aa5b1", "#2f6db5"])
    t = [r for r in res["tuning"] if isinstance(r.get("pop_weight"), str) or r.get("pop_weight") is not None]
    x0, w, h, top = 620, 260, 190, 66
    text(x0 + w / 2, 26, "Tuned popularity weight per retrain", 14, weight="bold")
    text(x0 + w / 2, 44, "tuning on our own outcomes drifts up", 11, fill="#555")
    o.append(f'<line x1="{x0}" y1="{top + h}" x2="{x0 + w}" y2="{top + h}" stroke="#444"/>')
    vals = [(r["run"][4:8], float(r["pop_weight"])) for r in t if r["pop_weight"] not in (None, "")]
    if vals:
        bw = w / len(vals)
        for i, (lab, v) in enumerate(vals):
            bh = h * v / 4.0
            o.append(f'<rect x="{x0 + i * bw + 2:.1f}" y="{top + h - bh:.1f}" width="{bw - 4:.1f}" height="{bh:.1f}" fill="#8e44ad"/>')
            text(x0 + i * bw + bw / 2, top + h - bh - 3, f"{v:g}", 9)
            if i % 2 == 0:
                text(x0 + i * bw + bw / 2, top + h + 14, f"{lab[:2]}-{lab[2:]}", 9)
    o.append("</svg>")
    return "\n".join(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    for k in ("--request-log", "--raw", "--users", "--updates", "--start", "--end", "--e3-start", "--e3-end", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--out-svg")
    a = ap.parse_args(argv)
    start, end, es, ee = ts(a.start), ts(a.end), ts(a.e3_start), ts(a.e3_end)
    catalog = catalog_ids(os.path.join(a.raw, "movies.jsonl"))
    keep = adults(a.users) - PROBE
    lo = min(start, es)
    hi = max(end, ee)
    watches = first_watches(a.raw, lo, hi, keep, catalog)
    res = {"windows": {"attribution": [a.start, a.end], "e3": [a.e3_start, a.e3_end]},
           "population": "adults (User API age >= 18), probe excluded, catalog movies only",
           "attribution": attribution(a.request_log, watches, start, end),
           "e3": e3(a.request_log, watches, es, ee),
           "tuning": tuning(a.updates)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    if a.out_svg:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_svg)), exist_ok=True)
        open(a.out_svg, "w").write(svg(res))
    at = res["attribution"]
    print(f"attribution: {at['attributed_share']:.1%} of {at['watch_pairs']:,} watch pairs; top-20 titles "
          f"{at['top20_attributed_share']:.1%}, rest {at['rest_attributed_share']:.1%}")
    for v in ("control", "diversified"):
        x = res["e3"].get(v)
        if x:
            print(f"e3 {v:11}: users {x['users']:,} requests {x['requests']:,} Hit@20 {x['hit_at_20']:.4f} plays {x['plays']:,} "
                  f"top-20 share {x['top20_share_of_plays']:.2%} distinct/1000 {x['distinct_titles_per_1000_plays']:.1f}")
    print("Saved", a.out)


if __name__ == "__main__":
    main()
