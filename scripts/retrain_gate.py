#!/usr/bin/env python3
"""
Helpers for scripts/retrain_and_deploy.sh, kept in Python so the decision
logic is unit-tested (tests/test_retrain_gate.py) instead of living in shell
heredocs.

    retrain_gate.py read-ndcg FILE
        Print accuracy["ndcg@20"] from an evaluation.json, bundle metadata.json or
        baseline sidecar (empty line if absent). NaN is printed as-is so the
        gate can reject it rather than the lookup silently skipping.
    retrain_gate.py gate --new X [--live Y] --max-drop D --min-ndcg F
        Print "VERDICT|DELTA|REASON". Exit 0 on PASS, 3 on FAIL.
    retrain_gate.py eval-bundle --model b --bundle DIR
        NDCG@20 of an existing serving bundle on the CURRENT processed split.
    retrain_gate.py prune --keep N --live-version V [--live-dir DIR] [--dry-run]
        Delete old version dirs, never the live/current ones.
    retrain_gate.py check-readable DIR
        Fail unless the bundle is readable by an unrelated uid (the container
        runs as 10001); warn if a parent directory blocks traversal.
"""
import argparse
import json
import math
import os
import shutil
import stat
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOLERANCE = 1e-9  # 0.46 - 0.44 is 0.020000000000000018 in binary floating point


def parse_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def decide(live, new, max_drop, min_ndcg):
    """
    (verdict, delta, reason). `live` None means no baseline (operator passed
    --first-deploy): only the absolute floor applies. Anything that is not a
    finite number, or not provably within limits, is FAIL; PASS must be
    positively established (NaN makes every comparison False).
    """
    new = parse_number(new)
    if not math.isfinite(new):
        return "FAIL", "nan", f"new NDCG@20 is not a finite number ({new})"
    if not new >= min_ndcg:
        return "FAIL", "nan", f"new NDCG@20 {new:.4f} is below the absolute floor {min_ndcg}"
    if live is None:
        return "PASS", "n/a", f"no baseline (first deploy); floor {min_ndcg} met"
    live = parse_number(live)
    if not math.isfinite(live):
        return "FAIL", "nan", f"live NDCG@20 baseline is not a finite number ({live})"
    drop = live - new
    if drop <= max_drop + TOLERANCE:
        return "PASS", f"{drop:+.4f}", f"drop within {max_drop}"
    return "FAIL", f"{drop:+.4f}", f"drop {drop:.4f} exceeds the allowed {max_drop}"


def read_ndcg(path):
    with open(path) as f:
        md = json.load(f)
    if not isinstance(md, dict):
        return ""
    # evaluation.json has "accuracy" at the top; bundle metadata.json and the
    # baseline sidecars nest it under "evaluation".
    ev = md.get("evaluation") or md
    return (ev.get("accuracy") or {}).get("ndcg@20", "")


def eval_bundle(key, bundle):
    sys.path.insert(0, REPO)
    from pipeline import evaluate as ev
    from pipeline.promote import SERVING_FILES
    from pipeline.split import load_split
    from pipeline.train import build_model
    model = build_model(key)
    model.load(os.path.join(bundle, SERVING_FILES[key]))
    train_data, test_data, _ = load_split()
    return ev.evaluate_model(model, train_data, test_data)["accuracy"]["ndcg@20"]


def version_dirs(root):
    if not os.path.isdir(root):
        return []
    dirs = [os.path.join(root, d) for d in os.listdir(root)
            if not d.startswith(".") and d != "current"
            and os.path.isdir(os.path.join(root, d)) and not os.path.islink(os.path.join(root, d))]
    return sorted(dirs, key=lambda p: (os.path.getmtime(p), p), reverse=True)


def prune(keep, protect, roots, dry_run=False):
    """Keep the `keep` newest dirs under each root plus anything in `protect`. Returns removed."""
    protected = {os.path.realpath(p) for p in protect if p}
    names = {os.path.basename(p.rstrip("/")) for p in protect if p}
    removed = []
    for root in roots:
        link = os.path.join(root, "current")
        if os.path.islink(link):
            protected.add(os.path.realpath(link))
            names.add(os.path.basename(os.path.realpath(link)))
        for path in version_dirs(root)[max(keep, 0):]:
            if os.path.realpath(path) in protected or os.path.basename(path) in names:
                continue
            removed.append(path)
            if not dry_run:
                shutil.rmtree(path)
    return removed


def check_readable(bundle):
    problems, warnings = [], []
    for dirpath, _, files in os.walk(bundle):
        if not os.stat(dirpath).st_mode & stat.S_IXOTH:
            problems.append(f"{dirpath} is not world-traversable")
        for name in files:
            p = os.path.join(dirpath, name)
            if not os.stat(p).st_mode & stat.S_IROTH:
                problems.append(f"{p} is not world-readable")
    parent = os.path.dirname(os.path.realpath(bundle))
    while parent != os.path.dirname(parent):
        if not os.stat(parent).st_mode & stat.S_IXOTH:
            warnings.append(f"{parent} is not world-traversable (a container uid may not reach the bundle)")
        parent = os.path.dirname(parent)
    return problems, warnings


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("read-ndcg"); s.add_argument("file")
    s = sub.add_parser("gate")
    s.add_argument("--new", required=True); s.add_argument("--live", default=None)
    s.add_argument("--max-drop", type=float, required=True); s.add_argument("--min-ndcg", type=float, required=True)
    s = sub.add_parser("eval-bundle"); s.add_argument("--model", default="b"); s.add_argument("--bundle", required=True)
    s = sub.add_parser("prune")
    s.add_argument("--keep", type=int, required=True); s.add_argument("--models-root", required=True)
    s.add_argument("--model", default="b"); s.add_argument("--protect", nargs="*", default=[])
    s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("check-readable"); s.add_argument("dir")
    a = p.parse_args(argv)

    if a.cmd == "read-ndcg":
        print(read_ndcg(a.file))
    elif a.cmd == "gate":
        verdict, delta, reason = decide(a.live or None, a.new, a.max_drop, a.min_ndcg)
        print(f"{verdict}|{delta}|{reason}")
        return 0 if verdict == "PASS" else 3
    elif a.cmd == "eval-bundle":
        print(repr(float(eval_bundle(a.model, a.bundle))))
    elif a.cmd == "prune":
        roots = [os.path.join(a.models_root, a.model), os.path.join(a.models_root, "cold_start"),
                 os.path.join(a.models_root, "serving")]
        for path in prune(a.keep, a.protect, roots, a.dry_run):
            print(path)
    elif a.cmd == "check-readable":
        problems, warnings = check_readable(a.dir)
        for w in warnings:
            print(f"WARNING: {w}")
        for x in problems:
            print(f"ERROR: {x}")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
