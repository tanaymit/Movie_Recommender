"""
Youth data audit (M4 incident): show that a model was not trained or evaluated on
data from users under 18, the way the regulator's audit will check it ("their own
picks of under-18 users against our training data").

    python -m pipeline youth-audit --bundle <data>/models/serving/<version>
    python -m pipeline youth-audit --bundle <dir> --processed <data>/processed --output audit.json
    python -m pipeline youth-audit --scan <data>/models        # every bundle: PASS/FAIL table

For one model directory (a serving bundle with model_b_content.pkl, or a
models/b/<version> directory with model.pkl) it checks:

1. provenance: metadata.json records the youth filter as enabled for the split the
   model was trained on (model.training_data.split.youth_filter);
2. the model itself: every user Model B knows (user2idx = its training users) and
   every user whose self-description it stores (user_text) has a known age >= 18;
   none of them is in the regulator's sample;
3. optionally the training files: if <processed>/train_data.pkl and test_data.pkl
   are the model's inputs (same sha256 as in its provenance), no user in them is a
   minor, of unknown age, or in the sample.

PASS only if every check passes. Exit 1 on FAIL. The report lists counts, plus up
to five sample IDs found (the regulator's own IDs), never other minors' IDs.

Not checked here, by design: the cold-start model holds per-movie counts only (no
user IDs; provenance ties it to the same run), and the bundled profiles.sqlite is a
lookup table for serving cold-start requests (inference), not training data.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys

from pipeline import config
from pipeline.compliance import FILTER_VERSION, is_adult, load_ages

DEFAULT_SAMPLE = os.path.join("evaluation", "results", "m4", "youth_incident",
                              "regulator_sample_under18.csv")
MODEL_FILES = ("model_b_content.pkl", "model.pkl")
RUN_RETURNS_EXIT_CODE = True   # python -m pipeline youth-audit exits 1 on FAIL


def load_sample(path):
    with open(path) as f:
        return {row["user_id"].strip() for row in csv.DictReader(f)}


def classify(users, ages, sample):
    """Counts of users who are in the sample, minors, or of unknown age."""
    users = set(map(str, users))
    minors = {u for u in users if ages.get(u) is not None and not is_adult(ages[u])}
    unknown = {u for u in users if not is_adult(ages.get(u)) and u not in minors}
    hits = users & sample
    return {"users": len(users), "regulator_sample": len(hits), "minors": len(minors),
            "unknown_age": len(unknown), "sample_examples": sorted(hits, key=int)[:5]}


def clean(c):
    return c["regulator_sample"] == 0 and c["minors"] == 0 and c["unknown_age"] == 0


def find_model_file(bundle):
    for name in MODEL_FILES:
        path = os.path.join(bundle, name)
        if os.path.exists(path):
            return path
    return None


def model_state(path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj if isinstance(obj, dict) else vars(obj)


def read_metadata(bundle):
    path = os.path.join(bundle, "metadata.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def training_data(md):
    """model.training_data in a serving bundle, training_data in a models/b dir."""
    nested = md.get("model") if isinstance(md.get("model"), dict) else {}
    return nested.get("training_data") or md.get("training_data") or {}


def processed_hashes(train_data):
    """Same encoding as pipeline.provenance.training_identity."""
    out = {}
    for key in ("ratings", "watches"):
        digest = hashlib.sha256()
        for row in train_data.get(key, []):
            digest.update((json.dumps(list(row), separators=(",", ":"), default=str) + "\n").encode())
        out[key] = digest.hexdigest()
    return out


def audit_bundle(bundle, ages, sample, processed=None):
    md = read_metadata(bundle)
    td = training_data(md)
    yf = (td.get("split") or {}).get("youth_filter") or {}
    report = {"bundle": os.path.abspath(bundle),
              "version": md.get("version"),
              "reasons": []}

    report["provenance"] = {
        "youth_filter_recorded": bool(yf.get("enabled")),
        **{k: yf.get(k) for k in ("policy", "version", "excluded_minors",
                                  "excluded_unknown_age", "excluded_users_sha256")}}
    if not yf.get("enabled"):
        report["reasons"].append("provenance: no youth filter recorded for the training split")

    model_file = find_model_file(bundle)
    if model_file is None:
        report["reasons"].append("no Model B file in the bundle; the model itself was not checked")
    else:
        state = model_state(model_file)
        report["model_file"] = os.path.basename(model_file)
        report["model_training_users"] = classify(state.get("user2idx") or {}, ages, sample)
        report["model_stored_self_descriptions"] = classify(state.get("user_text") or {}, ages, sample)
        for key in ("model_training_users", "model_stored_self_descriptions"):
            if not clean(report[key]):
                c = report[key]
                report["reasons"].append(
                    f"{key}: {c['regulator_sample']} regulator-sample users, {c['minors']} minors, "
                    f"{c['unknown_age']} of unknown age")

    if processed:
        report["training_files"] = audit_processed(processed, td, ages, sample, report["reasons"])

    report["verdict"] = "PASS" if not report["reasons"] else "FAIL"
    return report


def audit_processed(processed, td, ages, sample, reasons):
    paths = {n: os.path.join(processed, f"{n}_data.pkl") for n in ("train", "test")}
    if not all(os.path.exists(p) for p in paths.values()):
        return {"checked": False, "why": f"no train/test data in {processed}"}
    with open(paths["train"], "rb") as f:
        train = pickle.load(f)
    expected = {k: (v or {}).get("sha256")
                for k, v in (td.get("processed_inputs") or {}).items()}
    actual = processed_hashes(train)
    if not expected or any(expected.get(k) != actual[k] for k in actual):
        return {"checked": False, "why": "these train files are not this model's inputs "
                                         "(sha256 differs from its provenance)"}
    with open(paths["test"], "rb") as f:
        test = pickle.load(f)
    out = {"checked": True, "sha256_matches_provenance": True}
    for name, data in (("train", train), ("test", test)):
        users = {str(r[0]) for key in ("ratings", "watches") for r in data.get(key, [])}
        out[name] = classify(users, ages, sample)
        if not clean(out[name]):
            reasons.append(f"{name} data: {out[name]['regulator_sample']} regulator-sample users, "
                           f"{out[name]['minors']} minors, {out[name]['unknown_age']} of unknown age")
    return out


def scan(models_root, ages, sample):
    """Audit every model directory under models_root/serving and models_root/b."""
    rows = []
    for sub in ("serving", "b"):
        root = os.path.join(models_root, sub)
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if os.path.islink(path) or not os.path.isdir(path) or not find_model_file(path):
                continue
            r = audit_bundle(path, ages, sample)
            rows.append({"dir": f"{sub}/{name}", "verdict": r["verdict"],
                         "minors_in_model": r.get("model_training_users", {}).get("minors"),
                         "sample_in_model": r.get("model_training_users", {}).get("regulator_sample"),
                         "filter_recorded": r["provenance"]["youth_filter_recorded"]})
            print(f"  {rows[-1]['dir']:<34} {r['verdict']:<4}  filter recorded: "
                  f"{str(rows[-1]['filter_recorded']):<5}  minors in model: {rows[-1]['minors_in_model']}  "
                  f"regulator sample in model: {rows[-1]['sample_in_model']}", flush=True)
    return rows


def add_arguments(parser):
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--bundle", help="serving bundle or models/b/<version> directory")
    what.add_argument("--scan", metavar="MODELS_ROOT", help="audit every model under it")
    parser.add_argument("--sample", default=DEFAULT_SAMPLE, help="regulator's user_id,age CSV")
    parser.add_argument("--users", default=None, help="users.jsonl with ages (default <data>/raw)")
    parser.add_argument("--processed", default=None,
                        help="also check these train/test files if they are the model's inputs")
    parser.add_argument("--output", default=None, help="write the JSON report here")


def run(args):
    ages = load_ages(args.users or config.raw_path("users.jsonl"))
    sample = load_sample(args.sample)
    print(f"Youth audit (filter {FILTER_VERSION}): {len(sample)} regulator-sample users, "
          f"{len(ages):,} users with profiles")
    if args.scan:
        result = {"scan": scan(args.scan, ages, sample)}
        failed = sum(r["verdict"] != "PASS" for r in result["scan"])
    else:
        result = audit_bundle(args.bundle, ages, sample, args.processed)
        print(json.dumps(result, indent=2))
        failed = result["verdict"] != "PASS"
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved {args.output}")
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Youth data audit of a model")
    add_arguments(parser)
    sys.exit(run(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
