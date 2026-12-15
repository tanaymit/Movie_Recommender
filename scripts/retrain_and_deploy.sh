#!/usr/bin/env bash
#
# W8 - Automated model updates: retrain on recent data and deploy, with a gate.
#
#   lock -> baseline -> ingest (new messages) -> merge into the rolling window -> fetch
#     -> data quality -> freshness -> split -> tune
#     -> train -> evaluate -> OFFLINE GATE -> cold start -> promote (versioned bundle)
#     -> EXPERIMENT GUARD -> deploy -> smoke test (roll back on failure)
#     -> repoint serving/current -> prune
#
# Scheduled use (M3, deploy/install_retrain.sh, docs/m3/model_updates.md): each run
# ingests the new Kafka messages into a rolling raw window, refuses stale data, tunes Model B's pop_weight on
# the validation window (never the test window) and trains with it, and writes an
# evidence folder <data>/updates/<stamp>/ (log, /health before and after, gate,
# guard, tuning, deploy result, summary.json).
#
# Experiment guard: before deploying, the LIVE app container is inspected. While
# an experiment is running (EXPERIMENT_NAME set and its pre-registered horizon, from
# EXPERIMENT_ENDS_AT or docs/m3/experiments/<name>.json, not yet passed; unknown
# horizon = running) the bundle is trained, gated and promoted but NOT deployed
# (exit 7) unless --allow-during-experiment, which carries the running experiment's
# EXPERIMENT_* env over unchanged. An experiment whose horizon has PASSED is ended by
# the deploy (its env is not carried; --keep-ended-experiment overrides). The live
# container's request-log dir and profiles dir are always carried over.
#
# The gate is the point of this script. A retrain on fresh data can be *worse*
# than what is already live (a bad ingest window, a drift in the stream, a
# broken upstream API). Deploying that automatically would quietly degrade
# production. So the new version is evaluated on the held-out split and
# compared against the model currently serving, and the gate FAILS CLOSED:
#
#   * no baseline to compare against (live bundle without metadata.json, no
#     sidecar, /health down) -> the run aborts, unless the operator says so
#     with --baseline-ndcg X, --first-deploy, or --no-gate;
#   * a NaN / non-finite NDCG on either side is a FAIL, never a PASS;
#   * the new NDCG@20 must be >= --min-ndcg (absolute floor) AND must not drop
#     more than --max-ndcg-drop below the baseline.
#
# Baseline, in order: --baseline-ndcg; the live bundle re-evaluated on THIS
# run's split (apples to apples, when its model directory is readable here);
# otherwise the recorded NDCG@20 from the live bundle's metadata.json,
# <data>/models/evaluations/<version>.json, or the committed
# evaluation/results/m2/baselines/<version>.json. Recorded numbers were
# measured on an older split than the new model's, so they are only a
# sanity bound; the same-split number is the one to trust.
#
# Nothing is swapped until the gate passes, `serving/current` is only
# repointed after a successful deploy + smoke test, and scripts/deploy_docker.sh
# does the swap itself safely (verified candidate on a side port, rollback).
#
# Usage (from the repo root):
#     bash scripts/retrain_and_deploy.sh --dry-run        # train+gate, never deploy
#     bash scripts/retrain_and_deploy.sh --skip-ingest    # reuse the raw data on disk
#     bash scripts/retrain_and_deploy.sh --model b --num-messages 5000000 --port 8082
#
# Options:
#     --model M            a|b|c (default b, the deployed candidate)
#     --num-messages N     most NEW Kafka messages to ingest per run (default 40,000,000,
#                          about 10 h of traffic at the Oct 2026 rate). Ingest resumes
#                          from the offsets saved by the last run (no overlap); the first
#                          run, or one after retention ate the saved offset, reads the
#                          newest N.
#     --window-days D      rolling raw window in days of event time (default 7)
#     --max-watch-events N rolling raw window cap in watch rows (default 40,000,000):
#                          peak RAM of split/train is linear in it (6.3 GB measured at
#                          39.5 M), and at the real stream rate it binds before the days
#     --max-data-age-hours H  abort (exit 6) if the newest event is older than H
#                          hours (default 24; 0 disables, e.g. with --skip-ingest
#                          on an old copy)
#     --pop-weight X       Model B pop_weight, overriding the tuned value
#     --no-tune            skip the tuning step (train uses a matching tuning result
#                          if one exists, else the model default)
#     --allow-during-experiment  deploy even though an experiment is running (its
#                          EXPERIMENT_* env is carried over unchanged)
#     --keep-ended-experiment  carry EXPERIMENT_* over even after the experiment's
#                          registered horizon (default: an ended experiment is dropped)
#     --experiment-ends-at ISO   horizon override for the guard (UTC)
#     --profiles-dir D / --request-log-dir D   override what is carried over from
#                          the live container (needed on a first deploy)
#     --profile-lock-wait S  wait up to S seconds (default 3600) for a running
#                          profile refresh to finish; exit 9 if it does not
#     --max-ndcg-drop X    gate: allowed absolute NDCG@20 drop (default 0.02)
#     --min-ndcg X         gate: absolute NDCG@20 floor (default 0.30). Model A
#                          (ALS) scores 0.298 and the M1 production model
#                          0.463 on the same split, so 0.30 rejects broken or
#                          ALS-level models but no healthy content model.
#     --baseline-ndcg X    use X as the live NDCG@20 (overrides the lookup)
#     --first-deploy       there is genuinely no live model: allow a missing
#                          baseline (the --min-ndcg floor still applies)
#     --no-gate            deploy even if accuracy regressed (use deliberately)
#     --live-model-dir D   the live bundle dir (default <data>/models/serving/<live version>);
#                          used for the same-split evaluation and for rollback
#     --port PORT          production port for the swap (default 8082)
#     --bind ADDR          address for the public port (default 0.0.0.0)
#     --app-ports "A B"    blue/green app ports, passed to deploy_docker.sh
#     --name NAME          app container name, passed to deploy_docker.sh
#     --max-error-rate X   data quality: abort above this share of bad records (0.05)
#     --fail-on-drift      data quality: also abort on distribution drift
#                          (off by default: the drift check currently false-alarms)
#     --keep N             keep the N newest versions of each kind (default 5);
#                          the live bundle and `current` are never deleted
#     --skip-ingest        reuse <data>/raw instead of reading Kafka
#     --ingest-only        only ingest the new Kafka messages and merge them into the
#                          rolling window, then exit (no fetch/train/deploy). Cron runs
#                          this between the daily retrains so no hours are skipped
#                          (one run reads at most --num-messages, ~10 h of stream).
#                          Evidence goes to <data>/updates/ingest/<stamp>/.
#     --no-compact-watches keep per-minute watch rows (default: compact to one row per
#                          user/movie/hour, so --window-days binds instead of the row cap)
#     --dry-run            run everything except the deploy
#
# Exit codes: 3 gate failed, 4 no baseline (fail closed), 5 data quality failed,
# 6 stale data, 7 experiment running (not deployed), 8 live container could not
# be inspected, 9 profile refresh busy, 10 Kafka unreachable (no tunnel could be opened),
# 1 other error.
#
# Environment:
#     TEAM24_DATA_DIR  where raw/, processed/, models/ live (default <repo>/data)
#     PYTHON           interpreter to use (default python3)
#

set -euo pipefail
umask 022   # bundles are mounted into a container running as uid 10001

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

MODEL="b"
NUM_MESSAGES=40000000
WINDOW_DAYS=7
MAX_WATCH_EVENTS=40000000
MAX_NDCG_DROP=0.02
MIN_NDCG=0.30
BASELINE_NDCG=""
FIRST_DEPLOY=0
LIVE_MODEL_DIR=""
PORT=8082
BIND=0.0.0.0
APP_PORTS=""
NAME=""
MAX_ERROR_RATE=0.05
FAIL_ON_DRIFT=0
KEEP=5
SKIP_INGEST=0
INGEST_ONLY=0
COMPACT_WATCHES=1
DRY_RUN=0
USE_GATE=1
PYTHON="${PYTHON:-python3}"
MAX_DATA_AGE_HOURS=24
POP_WEIGHT=""
TUNE=1
ALLOW_EXPERIMENT=0
KEEP_ENDED=0
EXPERIMENT_ENDS_AT_OVERRIDE=""
PROFILES_DIR="${TEAM24_PROFILES_DIR:-}"
REQUEST_LOG_DIR="${TEAM24_REQUEST_LOG_DIR:-}"
PROFILE_LOCK_WAIT=3600

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)          MODEL="$2"; shift 2 ;;
        --num-messages)   NUM_MESSAGES="$2"; shift 2 ;;
        --max-ndcg-drop)  MAX_NDCG_DROP="$2"; shift 2 ;;
        --min-ndcg)       MIN_NDCG="$2"; shift 2 ;;
        --baseline-ndcg)  BASELINE_NDCG="$2"; shift 2 ;;
        --first-deploy)   FIRST_DEPLOY=1; shift ;;
        --live-model-dir) LIVE_MODEL_DIR="$2"; shift 2 ;;
        --port)           PORT="$2"; shift 2 ;;
        --bind)           BIND="$2"; shift 2 ;;
        --app-ports)      APP_PORTS="$2"; shift 2 ;;
        --name)           NAME="$2"; shift 2 ;;
        --max-error-rate) MAX_ERROR_RATE="$2"; shift 2 ;;
        --fail-on-drift)  FAIL_ON_DRIFT=1; shift ;;
        --keep)           KEEP="$2"; shift 2 ;;
        --skip-ingest)    SKIP_INGEST=1; shift ;;
        --ingest-only)    INGEST_ONLY=1; shift ;;
        --no-compact-watches) COMPACT_WATCHES=0; shift ;;
        --dry-run)        DRY_RUN=1; shift ;;
        --no-gate)        USE_GATE=0; shift ;;
        --max-data-age-hours) MAX_DATA_AGE_HOURS="$2"; shift 2 ;;
        --window-days)    WINDOW_DAYS="$2"; shift 2 ;;
        --max-watch-events) MAX_WATCH_EVENTS="$2"; shift 2 ;;
        --keep-ended-experiment) KEEP_ENDED=1; shift ;;
        --pop-weight)     POP_WEIGHT="$2"; shift 2 ;;
        --no-tune)        TUNE=0; shift ;;
        --allow-during-experiment) ALLOW_EXPERIMENT=1; shift ;;
        --experiment-ends-at) EXPERIMENT_ENDS_AT_OVERRIDE="$2"; shift 2 ;;
        --profiles-dir)   PROFILES_DIR="$2"; shift 2 ;;
        --request-log-dir) REQUEST_LOG_DIR="$2"; shift 2 ;;
        --profile-lock-wait) PROFILE_LOCK_WAIT="$2"; shift 2 ;;
        -h|--help)        awk 'NR>1 && /^#/ {print; next} NR>1 {exit}' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ "$MAX_DATA_AGE_HOURS" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "--max-data-age-hours needs a number" >&2; exit 2; }
[[ -z "$POP_WEIGHT" || "$POP_WEIGHT" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "--pop-weight needs a non-negative number" >&2; exit 2; }
[[ "$WINDOW_DAYS" =~ ^[0-9]+(\.[0-9]+)?$ && "$MAX_WATCH_EVENTS" =~ ^[0-9]+$ ]] || { echo "--window-days / --max-watch-events need numbers" >&2; exit 2; }
[[ "$PROFILE_LOCK_WAIT" =~ ^[0-9]+$ ]] || { echo "--profile-lock-wait needs whole seconds" >&2; exit 2; }
[[ "$KEEP" =~ ^[0-9]+$ ]] || { echo "--keep needs a non-negative integer" >&2; exit 2; }

DATA_DIR="${TEAM24_DATA_DIR:-$REPO/data}"
export TEAM24_DATA_DIR="$DATA_DIR"
MODELS_ROOT="$DATA_DIR/models"
SERVING_ROOT="$MODELS_ROOT/serving"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="${RETRAIN_LOG_DIR:-$DATA_DIR/logs}"
mkdir -p "$LOG_DIR" "$DATA_DIR"
LOG="$LOG_DIR/retrain_${STAMP}.log"
GATE_PY=("$PYTHON" "$REPO/scripts/retrain_gate.py")
GUARD_PY=("$PYTHON" "$REPO/scripts/retrain_guard.py")
EVID="$DATA_DIR/updates/$STAMP"
[[ "$INGEST_ONLY" -eq 0 ]] || EVID="$DATA_DIR/updates/ingest/$STAMP"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

# Kafka is only reachable through an SSH tunnel. The monitoring stack's tunnel
# lives inside its own container (network namespace), so a run from cron finds
# nothing on the host's localhost:9092 (2026-11-16: NoBrokersAvailable, exit 1).
# If the broker isn't reachable, open a tunnel for the ingest with the same key
# (env KAFKA_TUNNEL_KEY, else monitoring/.env) and close it right after.
KAFKA_TUNNEL_PID=""
port_open() { (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null; }
ensure_kafka() {
    local hp="${KAFKA_BOOTSTRAP:-localhost:9092}" host port key target i
    host="${hp%:*}"; port="${hp##*:}"
    if port_open "$host" "$port"; then log "Kafka reachable at $hp"; return 0; fi
    key="${KAFKA_TUNNEL_KEY:-$(grep -m1 '^KAFKA_TUNNEL_KEY=' "$REPO/monitoring/.env" 2>/dev/null | cut -d= -f2- | sed 's/^"//;s/"$//')}"
    target="${KAFKA_TUNNEL_TARGET:-tunnel@128.2.220.241}"
    if [[ -z "$key" || ! -r "$key" ]]; then
        log "ERROR: Kafka not reachable at $hp and no readable tunnel key (KAFKA_TUNNEL_KEY)"; return 1
    fi
    local fwd=(-L "127.0.0.1:$port:localhost:9092")
    grep -q '^00000000000000000000000000000001 ' /proc/net/if_inet6 2>/dev/null && fwd+=(-L "[::1]:$port:localhost:9092")
    log "Kafka not reachable at $hp: opening an SSH tunnel to $target for the ingest"
    ssh -i "$key" -NT "${fwd[@]}" -o BatchMode=yes -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ConnectTimeout=20 "$target" >>"$LOG" 2>&1 &
    KAFKA_TUNNEL_PID=$!
    for i in $(seq 1 30); do
        port_open 127.0.0.1 "$port" && { log "tunnel up (pid $KAFKA_TUNNEL_PID)"; return 0; }
        kill -0 "$KAFKA_TUNNEL_PID" 2>/dev/null || break
        sleep 1
    done
    log "ERROR: could not open the Kafka tunnel (ssh output above)"; return 1
}
close_kafka_tunnel() {
    if [[ -n "$KAFKA_TUNNEL_PID" ]]; then
        kill "$KAFKA_TUNNEL_PID" 2>/dev/null; wait "$KAFKA_TUNNEL_PID" 2>/dev/null; KAFKA_TUNNEL_PID=""
    fi
    return 0
}

# --------------------------------------------------------------------- lock
# Two overlapping runs would train into the same data dir and race on the
# split and the serving bundle, so a second run fails fast. flock where
# available, an atomic mkdir lock otherwise (same approach as deploy_docker.sh).
LOCK="$DATA_DIR/.retrain.lock"
MKDIR_LOCK=""
take_lock() {
    if command -v flock >/dev/null 2>&1; then
        exec 9>"$LOCK"
        flock -n 9 || { echo "ERROR: another retrain is running ($LOCK)" >&2; exit 1; }
        return
    fi
    local d="$LOCK.d"
    if ! mkdir "$d" 2>/dev/null; then
        if [[ -f "$d/pid" ]] && ! kill -0 "$(cat "$d/pid")" 2>/dev/null; then
            echo "WARNING: clearing a stale retrain lock ($d)" >&2
            rm -rf "$d"
            mkdir "$d" 2>/dev/null || { echo "ERROR: another retrain is running ($d)" >&2; exit 1; }
        else
            echo "ERROR: another retrain is running ($d)" >&2; exit 1
        fi
    fi
    echo $$ > "$d/pid"
    MKDIR_LOCK="$d"
}

# Evidence for the report: one folder per run, written on EVERY exit path, so a
# refused or failed run is on record too.
DEPLOYED=0 STATUS="" LIVE_VERSION="" NEW_VERSION="" STARTED_AT="$(date -u +%FT%TZ)"
finish() {
    local code=$?
    close_kafka_tunnel
    [[ -z "$MKDIR_LOCK" ]] || rm -rf "$MKDIR_LOCK"
    [[ -d "$EVID" ]] || return 0
    local status="$STATUS"
    if [[ -z "$status" ]]; then
        case "$code" in
            0) status=completed ;; 3) status=gate_failed ;; 4) status=no_baseline ;;
            5) status=data_quality_failed ;; 6) status=stale_data ;;
            7) status=refused_experiment ;; 8) status=guard_unknown ;;
            9) status=profile_refresh_busy ;; 10) status=kafka_unreachable ;; *) status=failed ;;
        esac
    fi
    [[ "$DEPLOYED" -eq 0 ]] || status=deployed
    cp -f "$LOG" "$EVID/retrain.log" 2>/dev/null || true
    cp -f "$DATA_DIR/raw/ingest_stats.json" "$EVID/ingest_stats.json" 2>/dev/null || true
    "${GUARD_PY[@]}" summary --out "$EVID/summary.json" status="$status" exit_code="$code" \
        started_at="$STARTED_AT" finished_at="$(date -u +%FT%TZ)" model="$MODEL" \
        live_version="$LIVE_VERSION" new_version="$NEW_VERSION" deployed="$DEPLOYED" \
        port="$PORT" pop_weight="${NEW_POP_WEIGHT:-}" pop_weight_source="${NEW_POP_SOURCE:-}" \
        new_ndcg20="${NEW_NDCG:-}" baseline_ndcg20="${LIVE_NDCG:-}" gate="${VERDICT:-}" \
        dry_run="$DRY_RUN" log="$LOG" 2>/dev/null || true
}
trap finish EXIT
take_lock
mkdir -p "$EVID"

# Fresh data MERGES into a rolling window instead of replacing it: ingest only
# what is new since the last run (saved per-partition offsets) into a staging
# dir, where it passes ingest's own quality gate; only then is it appended to
# <data>/raw, which is trimmed to --window-days and --max-watch-events. Watch
# rows are compacted to one row per (user, movie, hour) unless
# --no-compact-watches. The previous files stay in <data>/raw.prev/.
ingest_and_merge() {
    ensure_kafka || exit 10
    local stage="$DATA_DIR/raw.new" compact=()
    [[ "$COMPACT_WATCHES" -eq 0 ]] || compact=(--compact-watches)
    rm -rf "$stage"
    log "--- ingest: up to $NUM_MESSAGES new Kafka messages since the last run (staging $stage) ---"
    "$PYTHON" -m pipeline ingest --num-messages "$NUM_MESSAGES" --output "$stage" \
        --resume-from "$DATA_DIR/raw/ingest_offsets.json" 2>&1 | tee -a "$LOG"
    close_kafka_tunnel
    log "--- merge into the rolling window (${WINDOW_DAYS} days, max $MAX_WATCH_EVENTS watch rows${compact:+, compacted}) ---"
    "$PYTHON" -m pipeline merge-raw --new "$stage" --window-days "$WINDOW_DAYS" \
        --max-watch-events "$MAX_WATCH_EVENTS" "${compact[@]}" 2>&1 | tee -a "$LOG"
    rm -rf "$stage"
}

log "=== retrain_and_deploy: model=$MODEL data=$DATA_DIR stamp=$STAMP evidence=$EVID ==="
if [[ "$INGEST_ONLY" -eq 1 ]]; then
    ingest_and_merge
    STATUS=ingested
    log "ingest-only run done: new data merged into $DATA_DIR/raw; no training, no deploy"
    exit 0
fi
curl -s -m 5 "http://localhost:$PORT/health" > "$EVID/health_before.json" 2>/dev/null || true

# A profile refresh (cron, ~10:30 UTC) rewrites <profiles>/profiles.sqlite and
# the bundle build reads users.jsonl; do not run on top of it. Wait for its
# lock (flock, taken and released here), skip the run if it never frees up.
[[ -n "$PROFILES_DIR" || ! -d "$DATA_DIR/profiles" ]] || PROFILES_DIR="$DATA_DIR/profiles"
if [[ -n "$PROFILES_DIR" && -e "$PROFILES_DIR/.refresh.lock" ]] && command -v flock >/dev/null 2>&1; then
    if ! flock -w "$PROFILE_LOCK_WAIT" "$PROFILES_DIR/.refresh.lock" true; then
        log "SKIPPED: a profile refresh still holds $PROFILES_DIR/.refresh.lock after ${PROFILE_LOCK_WAIT}s; try again later"
        exit 9
    fi
fi

# ---------------------------------------------------------------- live model
LIVE_VERSION="$(curl -sf -m 5 "http://localhost:$PORT/health" 2>/dev/null \
    | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin).get("model_version",""))' 2>/dev/null || true)"

# The bundle directory serving right now: needed for the same-split
# evaluation and as the rollback target.
LIVE_DIR="$LIVE_MODEL_DIR"
if [[ -z "$LIVE_DIR" && -n "$LIVE_VERSION" && -d "$SERVING_ROOT/$LIVE_VERSION" ]]; then
    LIVE_DIR="$SERVING_ROOT/$LIVE_VERSION"
fi
[[ -z "$LIVE_DIR" || -d "$LIVE_DIR" ]] || { log "ERROR: --live-model-dir $LIVE_DIR is not a directory"; exit 2; }

# Recorded baseline NDCG@20. A bundle promoted by the pipeline carries
# metadata.json; the hand-assembled M1 bundle does not, so fall back to a
# sidecar in <models>/evaluations/, then to the baseline committed in the repo.
LIVE_NDCG="" BASELINE_SOURCE=""
if [[ -n "$BASELINE_NDCG" ]]; then
    LIVE_NDCG="$BASELINE_NDCG"; BASELINE_SOURCE="--baseline-ndcg"
elif [[ -n "$LIVE_VERSION" ]]; then
    for CANDIDATE in "$SERVING_ROOT/$LIVE_VERSION/metadata.json" \
                     "$DATA_DIR/models/evaluations/$LIVE_VERSION.json" \
                     "$REPO/evaluation/results/m2/baselines/$LIVE_VERSION.json"; do
        [[ -f "$CANDIDATE" ]] || continue
        LIVE_NDCG="$("${GATE_PY[@]}" read-ndcg "$CANDIDATE" 2>/dev/null || true)"
        if [[ -n "$LIVE_NDCG" ]]; then BASELINE_SOURCE="$CANDIDATE"; break; fi
    done
fi
log "live version: ${LIVE_VERSION:-<unknown: /health on :$PORT did not answer>} (recorded NDCG@20 ${LIVE_NDCG:-none}${BASELINE_SOURCE:+ from $BASELINE_SOURCE})"

# Fail closed BEFORE spending an ingest + train on a run that cannot be gated.
# (A same-split evaluation of the live bundle can still supply a baseline later.)
if [[ "$USE_GATE" -eq 1 && -z "$LIVE_NDCG" && "$FIRST_DEPLOY" -eq 0 && ( -z "$LIVE_DIR" ) ]]; then
    log "ERROR: offline gate has no baseline: no recorded NDCG@20 for live version '${LIVE_VERSION:-<unknown>}' and no live bundle to evaluate."
    log "       Refusing to deploy unchecked. Pass --baseline-ndcg X, or --first-deploy if nothing is live, or --no-gate to deploy anyway."
    exit 4
fi

# ------------------------------------------------------------------- ingest
if [[ "$SKIP_INGEST" -eq 0 ]]; then
    ingest_and_merge
    # Fresh data MERGES into a rolling window instead of replacing it: ingest
    # only what is new since the last run (saved per-partition offsets) into a
    # staging dir, where it passes ingest's own quality gate; only then is it
    # appended to <data>/raw, which is trimmed to --window-days and
    # --max-watch-events (the cap that bounds split/train RAM). The previous
    # files stay as hard links in <data>/raw.prev/ (rollback copy).
    log "--- fetch movie/user metadata for the new ids ---"
    "$PYTHON" -m pipeline fetch movies --from-data 2>&1 | tee -a "$LOG"
    "$PYTHON" -m pipeline fetch users --from-data 2>&1 | tee -a "$LOG" || \
        log "WARNING: user fetch failed; cold start will use whatever profiles are cached"
    # Restricted-movie list for the serving age filter (M4 safety), next to the
    # profile DB the app mounts. A failure keeps the previous list.
    "$PYTHON" -m pipeline safety-list 2>&1 | tee -a "$LOG" || \
        log "WARNING: safety-list failed; the app keeps the previous restricted-movie list"
else
    log "--- skipping ingest (--skip-ingest) ---"
fi

# --------------------------------------------------------------- freshness
# Never train on stale data, whether ingest just ran or --skip-ingest reused
# what was on disk: a dead tunnel or a broker that stopped must not turn into
# a "fresh" model built from last week.
FRESH="$("${GUARD_PY[@]}" freshness --raw "$DATA_DIR/raw" --max-age-hours "$MAX_DATA_AGE_HOURS")" || {
    log "ERROR: $FRESH"; exit 6; }
log "data freshness: $FRESH"

# ------------------------------------------------------------ data quality
# Gate the data before training on it: abort if more than --max-error-rate of
# the records fail validation. Each report is also the --reference for the next
# run. Drift is reported but only fails the run with --fail-on-drift: the drift
# check currently false-alarms on healthy data, so it must stay opt-in until
# that is fixed. (Raw Kafka log lines are not kept by ingest, so the kafka
# kind cannot be checked here; the fetched movie/user metadata can.)
QUALITY_DIR="$DATA_DIR/quality"
mkdir -p "$QUALITY_DIR"
QUALITY_EXTRA=()
[[ "$FAIL_ON_DRIFT" -eq 0 ]] || QUALITY_EXTRA+=(--fail-on-drift)
for KIND in movies users; do
    INPUT="$DATA_DIR/raw/$KIND.jsonl"
    if [[ ! -f "$INPUT" ]]; then
        log "WARNING: data quality: $INPUT missing, $KIND not checked"; continue
    fi
    REF=()
    [[ ! -f "$QUALITY_DIR/$KIND-latest.json" ]] || REF=(--reference "$QUALITY_DIR/$KIND-latest.json")
    log "--- data quality: $KIND (max error rate $MAX_ERROR_RATE) ---"
    "$PYTHON" -m pipeline quality --kind "$KIND" --input "$INPUT" \
        --output "$QUALITY_DIR/$KIND-$STAMP.json" --max-error-rate "$MAX_ERROR_RATE" \
        ${REF[@]+"${REF[@]}"} ${QUALITY_EXTRA[@]+"${QUALITY_EXTRA[@]}"} 2>&1 | tee -a "$LOG" || {
        log "ERROR: data quality check failed for $KIND (see $QUALITY_DIR/$KIND-$STAMP.json). NOT training."
        exit 5; }
    cp "$QUALITY_DIR/$KIND-$STAMP.json" "$QUALITY_DIR/$KIND-latest.json"
done

# ------------------------------------- split + train + evaluate (no promote)
# --no-promote so nothing reaches the serving directory before the gate runs.
# --version pins the version id to this run, so a concurrent or earlier run can
# never be picked up as "the latest".
# The split is made once; tuning sees only its TRAINING window (validation is
# carved out of train), and `run --reuse-split` trains on that same split, so
# the tuning result's cutoff matches and train picks it up.
log "--- split (version $STAMP) ---"
# Feedback loop (pipeline/feedback.py): the split needs the request log to tell which
# interactions our own recommendations caused. --request-log-dir wins; else the live app's
# /request-log mount; without one the popularity prior is unchanged (recorded in split_meta).
if [[ -z "${TEAM24_REQUEST_LOG_DIR:-}" ]]; then
    RL_DIR="$REQUEST_LOG_DIR"
    [[ -n "$RL_DIR" ]] || RL_DIR="$(docker inspect "${NAME:-team24-rec-$PORT}" \
        --format '{{range .Mounts}}{{if eq .Destination "/request-log"}}{{.Source}}{{end}}{{end}}' 2>/dev/null || true)"
    [[ -z "$RL_DIR" ]] || export TEAM24_REQUEST_LOG_DIR="$RL_DIR"
fi
log "request log for organic popularity: ${TEAM24_REQUEST_LOG_DIR:-none}"
"$PYTHON" -m pipeline split 2>&1 | tee -a "$LOG"
# Youth data compliance (M4 incident): no model may be trained or evaluated on
# data from users under 18. The split records the filter; refuse to go on
# without it. TEAM24_YOUTH_FILTER=0 (tests only) is the one way past this.
if ! "$PYTHON" - "$DATA_DIR/processed/split_meta.json" "$EVID/youth_filter.json" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
yf = json.load(open(sys.argv[1])).get("youth_filter") or {}
json.dump(yf, open(sys.argv[2], "w"), indent=2)
if not yf.get("enabled"):
    sys.exit("split_meta.json does not show the youth filter enabled")
print(f"youth filter: {yf['excluded_minors']:,} minors + {yf['excluded_unknown_age']:,} unknown-age "
      f"users excluded (sha256 {yf['excluded_users_sha256'][:12]}...)")
PY
then
    if [[ "${TEAM24_YOUTH_FILTER:-1}" == "0" ]]; then
        log "WARNING: youth filter disabled (TEAM24_YOUTH_FILTER=0); test runs only"
    else
        log "ERROR: training data is not youth-filtered; refusing to train"
        exit 1
    fi
fi
# Feedback loop (M4): the split's organic-popularity summary, as evidence for this run.
"$PYTHON" -c 'import json,sys; json.dump(json.load(open(sys.argv[1])).get("organic_popularity") or {}, open(sys.argv[2], "w"), indent=2)' \
    "$DATA_DIR/processed/split_meta.json" "$EVID/organic_popularity.json" 2>/dev/null || true
# Security (M4): the split's catalog filter result, as evidence for this run.
"$PYTHON" - "$DATA_DIR/processed/split_meta.json" "$EVID/catalog_filter.json" <<'PY' 2>&1 | tee -a "$LOG" || true
import json, sys
cf = json.load(open(sys.argv[1])).get("catalog_filter") or {}
json.dump(cf, open(sys.argv[2], "w"), indent=2)
if cf.get("enabled"):
    rows = cf.get("rows", {})
    print(f"catalog filter: {cf['unknown_movie_ids']:,} unknown movie IDs removed; "
          + ", ".join(f"{n} {r['removed']:,} of {r['before']:,}" for n, r in rows.items()))
else:
    print(f"catalog filter: off ({cf.get('reason', 'not recorded')})")
PY
TRAIN_EXTRA=()
if [[ -n "$POP_WEIGHT" ]]; then
    TRAIN_EXTRA=(--pop-weight "$POP_WEIGHT")
    log "pop_weight: $POP_WEIGHT (--pop-weight; tuning skipped)"
elif [[ "$TUNE" -eq 1 && "$MODEL" == "b" ]]; then
    log "--- tune pop_weight on the validation window (never the test window) ---"
    "$PYTHON" -m pipeline tune --model b --output "$EVID/tuning.json" 2>&1 | tee -a "$LOG"
else
    log "tuning skipped (--no-tune or model $MODEL)"
fi
log "--- train / evaluate (model $MODEL, version $STAMP) ---"
"$PYTHON" -m pipeline run --model "$MODEL" --version "$STAMP" --no-promote --reuse-split \
    ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"} 2>&1 | tee -a "$LOG"

NEW_VERSION="$STAMP"
VERSION_DIR="$MODELS_ROOT/$MODEL/$NEW_VERSION"
[[ -f "$VERSION_DIR/metadata.json" ]] || { log "ERROR: version $NEW_VERSION was not trained ($VERSION_DIR)"; exit 1; }
# Youth data audit (M4 incident): the new model and its train/test files must hold
# no user under 18, of unknown age, or from the regulator's sample. Never deploy a
# model that fails; the report is evidence for the regulator.
if [[ "$MODEL" == "b" ]]; then
    log "--- youth data audit of $NEW_VERSION ---"
    if "$PYTHON" -m pipeline youth-audit --bundle "$VERSION_DIR" \
            --processed "$DATA_DIR/processed" --output "$EVID/youth_audit.json" >>"$LOG" 2>&1; then
        log "youth data audit: PASS ($EVID/youth_audit.json)"
    else
        if [[ "${TEAM24_YOUTH_FILTER:-1}" == "0" ]]; then
            log "WARNING: youth audit failed with the filter disabled (TEAM24_YOUTH_FILTER=0); test runs only"
        else
            log "ERROR: youth data audit FAILED for $NEW_VERSION ($EVID/youth_audit.json); not deploying"
            exit 1
        fi
    fi
fi
EVAL_JSON="$VERSION_DIR/evaluation.json"
[[ -f "$EVAL_JSON" ]] || { log "ERROR: missing $EVAL_JSON"; exit 1; }
NEW_NDCG="$("${GATE_PY[@]}" read-ndcg "$EVAL_JSON")"
NEW_POP_WEIGHT="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pop_weight",""))' "$VERSION_DIR/metadata.json" 2>/dev/null || true)"
NEW_POP_SOURCE="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pop_weight_source",""))' "$VERSION_DIR/metadata.json" 2>/dev/null || true)"
log "new version: $NEW_VERSION (NDCG@20 ${NEW_NDCG:-missing}, pop_weight ${NEW_POP_WEIGHT:-n/a} [${NEW_POP_SOURCE:-n/a}])"

# -------------------------------------------------------------- offline gate
# The recorded baseline comes from an older split than this model was scored
# on. When the live bundle is readable here, score it on the NEW split too, so
# the comparison is apples to apples; --baseline-ndcg still wins.
if [[ "$USE_GATE" -eq 1 && -z "$BASELINE_NDCG" && -n "$LIVE_DIR" ]]; then
    if SAME_SPLIT="$("${GATE_PY[@]}" eval-bundle --model "$MODEL" --bundle "$LIVE_DIR" 2>>"$LOG")"; then
        log "live bundle ${LIVE_VERSION:-$LIVE_DIR} re-evaluated on this split: NDCG@20 $SAME_SPLIT (recorded: ${LIVE_NDCG:-none})"
        LIVE_NDCG="$SAME_SPLIT"; BASELINE_SOURCE="same-split evaluation of $LIVE_DIR"
    else
        log "WARNING: could not evaluate the live bundle on this split; using the recorded baseline (different split)"
    fi
fi

if [[ "$USE_GATE" -eq 0 ]]; then
    log "offline gate: SKIPPED (--no-gate)"
else
    if [[ -z "$LIVE_NDCG" ]]; then
        if [[ "$FIRST_DEPLOY" -eq 0 ]]; then
            log "ERROR: offline gate has no baseline to compare against. NOT deploying."
            log "       Pass --baseline-ndcg X, or --first-deploy if nothing is live, or --no-gate."
            exit 4
        fi
        log "offline gate: no baseline accepted (--first-deploy); only the floor $MIN_NDCG applies"
    fi
    set +e
    GATE="$("${GATE_PY[@]}" gate --new "$NEW_NDCG" ${LIVE_NDCG:+--live "$LIVE_NDCG"} \
        --max-drop "$MAX_NDCG_DROP" --min-ndcg "$MIN_NDCG")"
    set -e
    IFS='|' read -r VERDICT DELTA REASON <<<"$GATE"
    "${GUARD_PY[@]}" summary --out "$EVID/gate.json" verdict="$VERDICT" new_ndcg20="$NEW_NDCG" \
        baseline_ndcg20="${LIVE_NDCG:-}" baseline_source="${BASELINE_SOURCE:-}" drop="$DELTA" \
        max_drop="$MAX_NDCG_DROP" floor="$MIN_NDCG" reason="$REASON" || true
    log "offline gate: $VERDICT (baseline ${LIVE_NDCG:-none} [${BASELINE_SOURCE:-none}] -> new $NEW_NDCG, drop $DELTA, allowed $MAX_NDCG_DROP, floor $MIN_NDCG): $REASON"
    if [[ "$VERDICT" != "PASS" ]]; then
        log "ERROR: gate failed. NOT deploying."
        log "       The running service is untouched, still on ${LIVE_VERSION:-<unknown>}."
        log "       Inspect $EVAL_JSON, then re-run with --no-gate to override."
        exit 3
    fi
fi

# ------------------------------------------------- cold start + promote bundle
# Both steps are fatal: promote refuses a cold start from another run, so
# "promoting without it" could only have bundled a stale one or failed later.
log "--- cold start ---"
"$PYTHON" -m pipeline cold-start --version "$NEW_VERSION" 2>&1 | tee -a "$LOG"

# --no-current: serving/current is repointed only after the deploy succeeded.
# Promote's own personalization/coverage gate exits non-zero (pipefail) and
# stops the script here.
log "--- promote to a serving bundle ---"
"$PYTHON" -m pipeline promote --model "$MODEL" --version "$NEW_VERSION" \
    --bundle-version "$NEW_VERSION" --no-current 2>&1 | tee -a "$LOG"

BUNDLE="$SERVING_ROOT/$NEW_VERSION"
[[ -f "$BUNDLE/VERSION" ]] || { log "ERROR: promote did not create $BUNDLE"; exit 1; }
log "bundle: $BUNDLE (version $(cat "$BUNDLE/VERSION"))"
"${GATE_PY[@]}" check-readable "$BUNDLE" 2>&1 | tee -a "$LOG"

DEPLOY_ARGS=(--port "$PORT" --bind "$BIND")
[[ -z "$APP_PORTS" ]] || DEPLOY_ARGS+=(--app-ports "$APP_PORTS")
[[ -z "$NAME" ]] || DEPLOY_ARGS+=(--name "$NAME")

# ----------------------------------------------------------- experiment guard
# Inspect the app that is live right now. Refuse to replace it while an
# experiment runs (the bundle stays ready), and carry the live container's
# EXPERIMENT_* env, request-log dir and profiles dir into the new one, for the
# deploy and for a rollback redeploy alike.
GUARD_ARGS=(--container "${NAME:-team24-rec-$PORT}" --out "$EVID/guard.json" --args-out "$EVID/carry_args.txt")
[[ "$ALLOW_EXPERIMENT" -eq 0 ]] || GUARD_ARGS+=(--allow)
[[ "$KEEP_ENDED" -eq 0 ]] || GUARD_ARGS+=(--keep-ended)
[[ -z "$EXPERIMENT_ENDS_AT_OVERRIDE" ]] || GUARD_ARGS+=(--ends-at "$EXPERIMENT_ENDS_AT_OVERRIDE")
[[ -z "$PROFILES_DIR" ]] || GUARD_ARGS+=(--profiles-dir "$PROFILES_DIR")
[[ -z "$REQUEST_LOG_DIR" ]] || GUARD_ARGS+=(--request-log-dir "$REQUEST_LOG_DIR")
set +e
GUARD="$("${GUARD_PY[@]}" experiment "${GUARD_ARGS[@]}")"; GUARD_CODE=$?
set -e
log "experiment guard: $GUARD"
CARRY=()
[[ ! -s "$EVID/carry_args.txt" ]] || mapfile -t CARRY < "$EVID/carry_args.txt"
DEPLOY_ARGS+=(${CARRY[@]+"${CARRY[@]}"})
log "carried over from the live app: ${CARRY[*]:-nothing}"
if [[ "$GUARD_CODE" -ne 0 && "$DRY_RUN" -eq 1 ]]; then
    log "dry run: a real run would stop here (guard exit $GUARD_CODE) and not deploy"
elif [[ "$GUARD_CODE" -ne 0 ]]; then
    log "NOT deploying (guard exit $GUARD_CODE). The bundle is ready: $BUNDLE"
    log "to deploy it once the experiment is over:  bash scripts/deploy_docker.sh --model-dir '$BUNDLE' ${DEPLOY_ARGS[*]}"
    exit "$GUARD_CODE"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    log "=== dry run: gate passed and bundle built, not deploying ==="
    log "to deploy it:  bash scripts/deploy_docker.sh --model-dir '$BUNDLE' ${DEPLOY_ARGS[*]}"
    exit 0
fi

# ------------------------------------------------------------------- deploy
# deploy_docker.sh verifies a candidate container on a side port first and
# rolls back to the previous container if the swap fails before the old app
# is stopped. A failure AFTER that point (the smoke test below) is handled
# here by redeploying the previous bundle.
log "--- deploy (verified swap with rollback) ---"
bash scripts/deploy_docker.sh --model-dir "$BUNDLE" "${DEPLOY_ARGS[@]}" 2>&1 | tee -a "$LOG"
DEPLOYED=1   # traffic moved; a failed smoke test below rolls back and clears this
cp -f "$(ls -t "$REPO"/logs/deploy_docker_*.json 2>/dev/null | head -1)" "$EVID/deploy_result.json" 2>/dev/null || true

smoke_test() {
    log "--- smoke test on :$PORT ---"
    sleep 3
    local health served a b count
    health="$(curl -sf -m 10 "http://localhost:$PORT/health")" || { log "ERROR: /health did not answer after the deploy"; return 1; }
    served="$(echo "$health" | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin).get("model_version",""))')"
    log "/health model_version: $served"
    [[ "$served" == "$NEW_VERSION" ]] || { log "ERROR: serving '$served', expected '$NEW_VERSION'"; return 1; }
    a="$(curl -sf -m 5 "http://localhost:$PORT/recommend/120934" | md5sum | cut -d' ' -f1)" || return 1
    b="$(curl -sf -m 5 "http://localhost:$PORT/recommend/3" | md5sum | cut -d' ' -f1)" || return 1
    count="$(curl -sf -m 5 "http://localhost:$PORT/recommend/120934" | awk -F, '{print NF}')" || return 1
    [[ "$count" -ge 1 && "$count" -le 20 ]] || { log "ERROR: expected 1-20 ids, got $count"; return 1; }
    [[ "$a" != "$b" ]] || { log "ERROR: two users got identical lists (model may not have loaded)"; return 1; }
    log "smoke test OK: $count ids, different users get different lists"
}

if ! smoke_test; then
    DEPLOYED=0; STATUS=smoke_failed
    if [[ -n "$LIVE_DIR" && -d "$LIVE_DIR" ]]; then
        log "ROLLBACK: redeploying the previous bundle $LIVE_DIR"
        if bash scripts/deploy_docker.sh --model-dir "$LIVE_DIR" --no-build "${DEPLOY_ARGS[@]}" 2>&1 | tee -a "$LOG"; then
            log "rolled back to ${LIVE_VERSION:-$LIVE_DIR}; serving/current left untouched"
            DEPLOYED=0; STATUS=rolled_back
        else
            log "ERROR: ROLLBACK FAILED. Production may be serving a bad model: redeploy '$LIVE_DIR' by hand."
        fi
    else
        log "ERROR: smoke test failed and the previous bundle is unknown (pass --live-model-dir next time)."
        log "       Redeploy the previous bundle by hand with scripts/deploy_docker.sh."
    fi
    exit 1
fi

curl -s -m 5 "http://localhost:$PORT/health" > "$EVID/health_after.json" 2>/dev/null || true
# Only now does `current` move to the new bundle.
"$PYTHON" -c '
import sys
from pipeline import promote
promote.point_current(sys.argv[1], sys.argv[2])
' "$SERVING_ROOT" "$NEW_VERSION"
log "serving/current -> $NEW_VERSION"

# -------------------------------------------------------------------- prune
log "--- prune old versions (keep $KEEP) ---"
"${GATE_PY[@]}" prune --keep "$KEEP" --models-root "$MODELS_ROOT" --model "$MODEL" \
    --protect "$BUNDLE" "$NEW_VERSION" ${LIVE_DIR:+"$LIVE_DIR"} ${LIVE_VERSION:+"$LIVE_VERSION"} 2>&1 \
    | sed 's/^/pruned: /' | tee -a "$LOG" || true

log "=== done: ${LIVE_VERSION:-<unknown>} -> $NEW_VERSION ==="
log "log: $LOG"
