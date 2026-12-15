#!/usr/bin/env bash
#
# One-off backfill of the rolling raw window from Kafka (M4 O2).
#
# Until 2026-11-24 the "7-day" window held ~24 h: per-minute watch rows hit the
# 40 M row cap. With compaction (merge-raw --compact-watches) a real multi-day
# window fits, but it would take a week of daily runs to fill. Kafka retains
# ~9 days, so this script rebuilds the window in one go:
#
#   1. takes the retrain lock (waits; a running retrain/ingest finishes first)
#   2. opens an SSH tunnel if nothing listens on localhost:9092
#   3. ingests the newest --num-messages (split evenly over partitions) into
#      <data>/raw.backfill.new  (no --resume-from: a fresh window)
#   4. merges that into an EMPTY <data>/raw.backfill with compaction
#   5. swaps ratings.csv, watches.csv, ingest_offsets.json, ingest_stats.json
#      into <data>/raw (movies.jsonl, users.jsonl stay); the old four files are
#      kept in <data>/raw.before-backfill/
#
# The live model and serving are untouched; the next scheduled retrain trains
# on the new window. Messages that arrive during the backfill are picked up by
# the next run (offsets = end offsets at the start of the backfill).
#
#     bash scripts/backfill_raw.sh --num-messages 578000000   # ~5 days, ~6 h at ~27k msg/s
#     bash scripts/backfill_raw.sh --num-messages 200000 --dry-run   # small rehearsal, no swap
#
# Exit codes: 0 ok, 1 failed (raw untouched), 2 usage, 10 Kafka unreachable.
set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
NUM_MESSAGES=""
DRY_RUN=0
WINDOW_DAYS=7
while (( $# )); do
    case "$1" in
        --num-messages) NUM_MESSAGES="$2"; shift 2 ;;
        --window-days) WINDOW_DAYS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ "$NUM_MESSAGES" =~ ^[0-9]+$ ]] || { echo "--num-messages N is required" >&2; exit 2; }

DATA_DIR="${TEAM24_DATA_DIR:-$REPO/data}"
export TEAM24_DATA_DIR="$DATA_DIR"
PYTHON="${PYTHON:-python3}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$DATA_DIR/logs"
LOG="$DATA_DIR/logs/backfill_${STAMP}.log"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
STAGE="$DATA_DIR/raw.backfill.new"
NEWRAW="$DATA_DIR/raw.backfill"
TUNNEL_PID=""
cleanup() { [[ -z "$TUNNEL_PID" ]] || kill "$TUNNEL_PID" 2>/dev/null || true; rm -rf "$STAGE"; }
trap cleanup EXIT

exec 9>"$DATA_DIR/.retrain.lock"
log "waiting for the retrain lock ($DATA_DIR/.retrain.lock)"
flock 9
log "=== backfill: newest $NUM_MESSAGES Kafka messages -> $NEWRAW (window ${WINDOW_DAYS} d, compacted) dry_run=$DRY_RUN ==="

port_open() { (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null; }
if ! port_open 127.0.0.1 9092; then
    KEY="${KAFKA_TUNNEL_KEY:-$(sed -n 's/^KAFKA_TUNNEL_KEY=//p' "$REPO/monitoring/.env" 2>/dev/null | tail -1)}"
    [[ -r "$KEY" ]] || { log "ERROR: Kafka not reachable and no readable tunnel key"; exit 10; }
    ssh -i "$KEY" -NT -L 127.0.0.1:9092:localhost:9092 -o BatchMode=yes -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ConnectTimeout=20 \
        "${KAFKA_TUNNEL_TARGET:-tunnel@128.2.220.241}" >>"$LOG" 2>&1 &
    TUNNEL_PID=$!
    for _ in $(seq 30); do port_open 127.0.0.1 9092 && break; sleep 1; done
    port_open 127.0.0.1 9092 || { log "ERROR: tunnel did not come up"; exit 10; }
    log "opened SSH tunnel (pid $TUNNEL_PID)"
fi

rm -rf "$STAGE" "$NEWRAW"
log "--- ingest (fresh window, no resume) into $STAGE ---"
"$PYTHON" -m pipeline ingest --num-messages "$NUM_MESSAGES" --output "$STAGE" 2>&1 | tee -a "$LOG"
[[ -z "$TUNNEL_PID" ]] || { kill "$TUNNEL_PID" 2>/dev/null || true; TUNNEL_PID=""; }

log "--- merge into an empty $NEWRAW with compaction ---"
"$PYTHON" - "$STAGE" "$NEWRAW" "$WINDOW_DAYS" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
from pipeline.merge import merge_raw
s = merge_raw(sys.argv[1], raw_dir=sys.argv[2], window_days=float(sys.argv[3]),
              keep_prev=False, compact=True)
print(json.dumps({k: s[k] for k in ("window_start", "window_end", "bound_by", "watches_compacted")}))
PY

if [[ "$DRY_RUN" -eq 1 ]]; then
    log "dry run: new window built in $NEWRAW; $DATA_DIR/raw NOT changed"
    exit 0
fi

log "--- swap the new window into $DATA_DIR/raw (old files -> raw.before-backfill/) ---"
BACKUP="$DATA_DIR/raw.before-backfill"
rm -rf "$BACKUP"; mkdir -p "$BACKUP"
for f in ratings.csv watches.csv ingest_offsets.json ingest_stats.json; do
    [[ -e "$DATA_DIR/raw/$f" ]] && ln "$DATA_DIR/raw/$f" "$BACKUP/$f"
done
for f in ratings.csv watches.csv ingest_stats.json ingest_offsets.json; do   # offsets last
    [[ -e "$NEWRAW/$f" ]] && mv -f "$NEWRAW/$f" "$DATA_DIR/raw/$f"
done
rm -rf "$NEWRAW"
log "backfill done: $(head -1 "$DATA_DIR/raw/watches.csv"); $(($(wc -l < "$DATA_DIR/raw/watches.csv") - 1)) watch rows"
