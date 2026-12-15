#!/usr/bin/env python3
"""
Safety audit (M4): how often are age-restricted movies recommended to minors, before vs
after the age filter (serving/safety.py) went live?

For each request in the request log: the user's age (User API, users.jsonl), the US
certification of each recommended movie (movies.jsonl, most restrictive US rating), and
whether the list holds a movie the user is too young for (R under 17, NC-17 under 18).
Two equal windows around --deploy; per age group:

  restricted_share   share of recommendation slots that are R/NC-17 (for under-17s)
  lists_with_any     share of lists holding at least one movie restricted for that user
  full_lists         share of lists with all 20 movies (the filter must not shorten lists)

Audit before any deploy: give --deploy as the end of the window and only "before" is
meaningful. Writes JSON and an SVG figure.

    python3 evaluation/safety_audit.py --request-log /path/to/shared-data/request-log \\
        --users ~/team24-data/profiles/users.jsonl --movies ~/team24-data/raw/movies.jsonl \\
        --deploy <UTC time the filter went live> --hours 12 \\
        --out-json evaluation/results/m4/safety/safety_audit.json \\
        --out-svg docs/m4/figures/safety_before_after.svg
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serving.safety import MIN_AGE, us_certification  # noqa: E402

GROUPS = ("under17", "age17", "adult", "unknown")


def parse_ts(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t.astimezone(timezone.utc).replace(tzinfo=None) if t.tzinfo else t


def group_of(age):
    if not isinstance(age, int) or isinstance(age, bool):
        return "unknown"
    return "under17" if age < 17 else "age17" if age == 17 else "adult"


def too_young(age, cert):
    return isinstance(age, int) and cert in MIN_AGE and age < MIN_AGE[cert]


def load_certs(path):
    certs = {}
    with open(path) as f:
        for line in f:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if isinstance(m, dict) and m.get("id"):
                certs[str(m["id"])] = us_certification(m)
    return certs


def load_ages(path):
    ages = {}
    with open(path) as f:
        for line in f:
            try:
                u = json.loads(line)
            except ValueError:
                continue
            if isinstance(u, dict) and u.get("user_id") is not None:
                ages[str(u["user_id"])] = u.get("age")
    return ages


def audit(log_dir, ages, certs, windows):
    acc = {w: defaultdict(lambda: defaultdict(int)) for w in windows}
    days = set()
    for s, e in windows.values():
        d = s
        while d <= e:
            days.add(d.strftime("%Y%m%d"))
            d += timedelta(days=1)
    for path in sorted(glob.glob(os.path.join(log_dir, "requests-*.jsonl"))):
        if os.path.basename(path).split("-")[1] not in days:
            continue
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    ts = parse_ts(r["ts"])
                except (ValueError, KeyError):
                    continue
                if r.get("route") == "invalid":
                    continue
                for w, (s, e) in windows.items():
                    if s <= ts < e:
                        age = ages.get(str(r["user_id"]))
                        recs = r.get("recs") or []
                        a = acc[w][group_of(age)]
                        a["requests"] += 1
                        a["slots"] += len(recs)
                        a["r_nc17_slots"] += sum(certs.get(m) in MIN_AGE for m in recs)
                        a["nc17_slots"] += sum(certs.get(m) == "NC-17" for m in recs)
                        a["lists_with_any"] += any(too_young(age, certs.get(m)) for m in recs)
                        a["full_lists"] += len(recs) >= 20
    out = {}
    for w in windows:
        out[w] = {}
        for g in GROUPS:
            a = acc[w][g]
            n, slots = a["requests"], a["slots"]
            out[w][g] = {"requests": n,
                         "restricted_share": a["r_nc17_slots"] / slots if slots else None,
                         "nc17_slots": a["nc17_slots"],
                         "lists_with_any": a["lists_with_any"] / n if n else None,
                         "full_lists": a["full_lists"] / n if n else None}
    return out


def has_after(result, min_requests=100):
    """Enough under-17 requests after the deploy to draw an "after" bar at all."""
    return (result["windows_result"]["after"]["under17"]["requests"] or 0) >= min_requests


def svg(result):
    W, H = 720, 320
    before, after = "#9aa5b1", "#c0392b"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica,Arial,sans-serif" font-size="12">', f'<rect width="{W}" height="{H}" fill="#fff"/>']

    def text(x, y, s, size=12, anchor="middle", weight="normal", fill="#222"):
        s = str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" fill="{fill}">{s}</text>')

    def panel(x0, title, key, groups, note):
        w, h, top = 300, 190, 62
        text(x0 + w / 2, 26, title, 14, weight="bold")
        text(x0 + w / 2, 44, note, 11, fill="#555")
        o.append(f'<line x1="{x0}" y1="{top + h}" x2="{x0 + w}" y2="{top + h}" stroke="#444"/>')
        gw = w / len(groups)
        for i, g in enumerate(groups):
            for j, (wname, col) in enumerate((("before", before), ("after", after))):
                if wname == "after" and not has_after(result):
                    continue
                v = result["windows_result"][wname][g][key]
                if v is None:
                    continue
                bh = h * v
                x = x0 + i * gw + gw * 0.18 + j * gw * 0.32
                o.append(f'<rect x="{x:.1f}" y="{top + h - bh:.1f}" width="{gw * 0.3:.1f}" '
                         f'height="{bh:.1f}" fill="{col}"/>')
                text(x + gw * 0.15, top + h - bh - 4, f"{v:.0%}", 11)
            text(x0 + i * gw + gw / 2, top + h + 16, g)

    panel(20, "R/NC-17 share of recommendations", "restricted_share", ("under17", "adult"),
          "share of the 20 slots")
    panel(380, "Lists with a movie the user is too young for", "lists_with_any", ("under17", "age17"),
          "R under 17, NC-17 under 18")
    wb, wa = result["windows"]["before"], result["windows"]["after"]
    o.append(f'<rect x="150" y="{H - 34}" width="12" height="12" fill="{before}"/>')
    text(168, H - 24, f"before ({wb[0][5:16]} to {wb[1][5:16]} UTC)", anchor="start")
    if has_after(result):
        o.append(f'<rect x="420" y="{H - 34}" width="12" height="12" fill="{after}"/>')
        text(438, H - 24, f"after ({wa[0][5:16]} to {wa[1][5:16]} UTC)", anchor="start")
    else:
        text(420, H - 24, "after: filter not live yet (baseline only)", anchor="start", fill="#555")
    o.append("</svg>")
    return "\n".join(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--request-log", required=True)
    ap.add_argument("--users", required=True)
    ap.add_argument("--movies", required=True)
    ap.add_argument("--deploy", required=True, help="UTC time the age filter went live")
    ap.add_argument("--hours", type=float, default=12)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-svg")
    a = ap.parse_args(argv)
    deploy, span = parse_ts(a.deploy), timedelta(hours=a.hours)
    windows = {"before": (deploy - span, deploy), "after": (deploy, deploy + span)}
    result = {"deploy_utc": deploy.isoformat() + "Z",
              "windows": {k: [s.isoformat() + "Z", e.isoformat() + "Z"] for k, (s, e) in windows.items()},
              "rule": {c: f"under {m}" for c, m in MIN_AGE.items()},
              "windows_result": audit(a.request_log, load_ages(a.users), load_certs(a.movies), windows)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(result, f, indent=2)
    for w in windows:
        for g in GROUPS:
            s = result["windows_result"][w][g]
            if s["requests"]:
                print(f"{w:<6} {g:<8} requests {s['requests']:>8,}  R/NC-17 share {s['restricted_share']:.1%}  "
                      f"lists with a too-old movie {s['lists_with_any']:.1%}  full lists {s['full_lists']:.1%}")
    if a.out_svg:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_svg)), exist_ok=True)
        with open(a.out_svg, "w") as f:
            f.write(svg(result))
    print(f"Saved {a.out_json}" + (f" and {a.out_svg}" if a.out_svg else ""))


if __name__ == "__main__":
    main()
