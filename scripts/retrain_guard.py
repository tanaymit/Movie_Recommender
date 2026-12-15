#!/usr/bin/env python3
"""
Safety helpers for scripts/retrain_and_deploy.sh (M3 scheduled updates), kept
in Python so the decisions are unit-tested (tests/test_retrain_guard.py).

    retrain_guard.py freshness --raw DIR --max-age-hours H [--now ISO]
        Newest event time in <raw>/ratings.csv and watches.csv. Exit 6 (and say
        so) when it is older than H hours, or no event can be read. H = 0
        disables the check.

    retrain_guard.py experiment --container NAME --out guard.json --args-out FILE
            [--allow] [--keep-ended] [--ends-at ISO] [--registry-dir DIR] [--profiles-dir D]
            [--request-log-dir D] [--now ISO]
        Inspect the LIVE app container and decide whether a deploy may replace
        it. Writes the decision to --out and, to --args-out, one deploy_docker.sh
        argument per line that carries the live container's settings over:
        the request-log dir and the profiles dir (--request-log-dir /
        --profiles-dir), always, plus every EXPERIMENT_* env var (--env K=V)
        only for a RUNNING experiment deployed with --allow (or an ended one
        with --keep-ended): an experiment whose horizon has passed is ended
        by the deploy. Prints
        "VERDICT|reason". Exit 0 = deploy allowed, 7 = refused because an
        experiment is running, 8 = the live container could not be inspected.

        An experiment is active when the live container has EXPERIMENT_NAME set
        and its pre-registered horizon has not passed. The horizon comes from,
        in order: --ends-at, the container's EXPERIMENT_ENDS_AT, then
        <registry-dir>/<EXPERIMENT_NAME>.json ("ends_at"; ignored when its
        "salt" differs from the live EXPERIMENT_SALT). No known horizon =
        active: an experiment is never assumed to be over.

    retrain_guard.py summary --out FILE key=value ...
        Write a small JSON evidence record (values stay strings).
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REGISTRY = os.path.join(REPO, "docs", "m3", "experiments")
EXIT_STALE, EXIT_EXPERIMENT, EXIT_UNKNOWN = 6, 7, 8


def parse_time(value):
    """ISO-8601 -> aware UTC datetime (naive input is UTC; 'Z' accepted)."""
    text = str(value).strip().replace("Z", "+00:00").replace(" ", "T", 1)
    dt = datetime.fromisoformat(text)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- freshness

def newest_event(path, tail_bytes=1 << 18):
    """Newest timestamp among the last lines of a raw CSV (None if unreadable/empty)."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - tail_bytes))
            lines = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    best = None
    for line in lines[-2000:]:
        try:
            ts = parse_time(line.split(",", 1)[0])
        except ValueError:
            continue            # header or a partial first line
        best = ts if best is None or ts > best else best
    return best


def check_freshness(raw_dir, max_age_hours, now=None):
    """(ok, message, newest). Partitions interleave, so the tail's max is the newest event."""
    now = now or datetime.now(timezone.utc)
    if not max_age_hours:
        return True, "freshness check disabled (--max-data-age-hours 0)", None
    stamps = [t for t in (newest_event(os.path.join(raw_dir, n))
                          for n in ("ratings.csv", "watches.csv")) if t]
    if not stamps:
        return False, f"no readable events in {raw_dir}/ratings.csv or watches.csv", None
    newest = max(stamps)
    age = (now - newest).total_seconds() / 3600
    if age > max_age_hours:
        return False, (f"newest event is {iso(newest)}, {age:.1f} h old (limit {max_age_hours:g} h): "
                       f"refusing to train on stale data"), newest
    return True, f"newest event {iso(newest)} ({age:.1f} h old, limit {max_age_hours:g} h)", newest


# --------------------------------------------------------------- experiment

def docker_inspect(name):
    """('ok', json) | ('absent', None) | ('error', message). Falls back to `sg docker`."""
    attempts = [["docker", "inspect", name], ["sg", "docker", "-c", f"docker inspect {name}"]]
    err = ""
    for cmd in attempts:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            err = str(exc)
            continue
        if r.returncode == 0:
            try:
                return "ok", json.loads(r.stdout)[0]
            except (ValueError, IndexError):
                return "error", f"unparsable docker inspect output for {name}"
        err = (r.stderr or r.stdout).strip()
        if "no such" in err.lower():
            return "absent", None
        if "permission denied" not in err.lower():
            break
    return "error", err or "docker inspect failed"


def container_env(info):
    env = {}
    for item in (info.get("Config") or {}).get("Env") or []:
        key, _, value = item.partition("=")
        env[key] = value
    return env


def mount_source(info, destination):
    for m in info.get("Mounts") or []:
        if m.get("Destination") == destination:
            return m.get("Source")
    return None


def registry_horizon(name, salt, registry_dir):
    """(ends_at or None, note) from <registry>/<name>.json."""
    path = os.path.join(registry_dir, f"{name}.json")
    if not os.path.isfile(path):
        return None, f"no registered horizon at {path}"
    try:
        with open(path) as f:
            reg = json.load(f)
        ends = parse_time(reg["ends_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None, f"unreadable registry file {path}"
    if reg.get("salt") and salt and str(reg["salt"]) != salt:
        return None, f"{path} is for salt {reg['salt']}, live salt is {salt}"
    return ends, f"registry {path}"


def decide_experiment(state, info, now, allow=False, ends_at=None, registry_dir=DEFAULT_REGISTRY,
                      profiles_dir=None, request_log_dir=None, keep_ended=False):
    """
    Returns (exit_code, record, carry_args). `record` is the evidence dict.
    """
    record = {"checked_at": iso(now), "allowed_by_flag": bool(allow)}
    carry = []
    if state == "error":
        record.update(verdict="UNKNOWN", reason=f"could not inspect the live container: {info}")
        return (0 if allow else EXIT_UNKNOWN), record, carry
    if state == "absent":
        record.update(verdict="CLEAR", active=False, reason="no live container to replace")
        carry = ([f"--profiles-dir", profiles_dir] if profiles_dir else []) + \
                ([f"--request-log-dir", request_log_dir] if request_log_dir else [])
        return 0, record, carry

    env = container_env(info)
    labels = (info.get("Config") or {}).get("Labels") or {}
    experiment_env = {k: v for k, v in sorted(env.items()) if k.startswith("EXPERIMENT_")}
    log_dir = request_log_dir or labels.get("team24.request_log_dir") or mount_source(info, "/request-log")
    prof_dir = profiles_dir or labels.get("team24.profiles_dir") or mount_source(info, "/profiles")
    if log_dir:
        carry += ["--request-log-dir", log_dir]
    if prof_dir:
        carry += ["--profiles-dir", prof_dir]
    # The age filter (SAFETY_*, serving/safety.py) and the fairness spreading
    # (DIVERSIFY*, serving/diversify.py) are standing settings, not experiments:
    # always carried, so a retrain never silently turns them off.
    safety_env = {k: v for k, v in sorted(env.items())
                  if k.startswith("SAFETY_") or k == "DIVERSIFY" or k.startswith("DIVERSIFY_")}
    for k, v in safety_env.items():
        carry += ["--env", f"{k}={v}"]
    record.update(experiment_env=experiment_env, request_log_dir=log_dir, profiles_dir=prof_dir,
                  experiment_env_carried=False, safety_env=safety_env)

    def carry_experiment():
        for k, v in experiment_env.items():
            carry.extend(["--env", f"{k}={v}"])
        record["experiment_env_carried"] = True

    name = env.get("EXPERIMENT_NAME", "")
    if not name:
        record.update(verdict="CLEAR", active=False, reason="live app runs no experiment")
        return 0, record, carry

    horizon, source = None, ""
    if ends_at:
        horizon, source = parse_time(ends_at), "--experiment-ends-at"
    elif env.get("EXPERIMENT_ENDS_AT"):
        try:
            horizon, source = parse_time(env["EXPERIMENT_ENDS_AT"]), "live EXPERIMENT_ENDS_AT"
        except ValueError:
            source = "unparsable live EXPERIMENT_ENDS_AT"
    if horizon is None:
        horizon, note = registry_horizon(name, env.get("EXPERIMENT_SALT", ""), registry_dir)
        source = source and f"{source}; {note}" or note
    record.update(experiment=name, ends_at=iso(horizon) if horizon else None, horizon_source=source)

    if horizon is not None and now >= horizon:
        if keep_ended:
            carry_experiment()
            note = "carried over anyway (--keep-ended-experiment)"
        else:
            note = "not carried over"
        record.update(verdict="CLEAR", active=False,
                      reason=f"experiment {name} ended at {iso(horizon)}; {note}")
        return 0, record, carry
    why = (f"experiment {name} is running until {iso(horizon)}" if horizon
           else f"experiment {name} is running and no end time is registered ({source})")
    record.update(active=True)
    if allow:
        carry_experiment()
        record.update(verdict="ALLOWED", reason=f"{why}; deploying anyway (--allow-during-experiment), "
                                                f"EXPERIMENT_* settings carried over")
        return 0, record, carry
    record.update(verdict="REFUSED", reason=f"{why}; the bundle is built but NOT deployed "
                                            f"(--allow-during-experiment to override)")
    return EXIT_EXPERIMENT, record, carry


# --------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("freshness")
    s.add_argument("--raw", required=True)
    s.add_argument("--max-age-hours", type=float, required=True)
    s.add_argument("--now")
    s = sub.add_parser("experiment")
    s.add_argument("--container", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--args-out", required=True)
    s.add_argument("--allow", action="store_true")
    s.add_argument("--keep-ended", action="store_true")
    s.add_argument("--ends-at")
    s.add_argument("--registry-dir", default=DEFAULT_REGISTRY)
    s.add_argument("--profiles-dir")
    s.add_argument("--request-log-dir")
    s.add_argument("--now")
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    s.add_argument("pairs", nargs="*")
    a = p.parse_args(argv)

    if a.cmd == "freshness":
        now = parse_time(a.now) if a.now else None
        ok, message, _ = check_freshness(a.raw, a.max_age_hours, now)
        print(message)
        return 0 if ok else EXIT_STALE
    if a.cmd == "experiment":
        now = parse_time(a.now) if a.now else datetime.now(timezone.utc)
        state, info = docker_inspect(a.container)
        code, record, carry = decide_experiment(
            state, info, now, a.allow, a.ends_at, a.registry_dir, a.profiles_dir, a.request_log_dir, a.keep_ended)
        record["container"] = a.container
        with open(a.out, "w") as f:
            json.dump(record, f, indent=2)
        with open(a.args_out, "w") as f:
            f.write("".join(arg + "\n" for arg in carry))
        print(f"{record['verdict']}|{record['reason']}")
        return code
    if a.cmd == "summary":
        record = dict(pair.partition("=")[::2] for pair in a.pairs)
        with open(a.out, "w") as f:
            json.dump(record, f, indent=2)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
