#!/usr/bin/env bash
#
# Install (or remove) the user crontab entry that runs scripts/retrain_and_deploy.sh
# on a schedule (M3 regular model updates; see docs/m3/model_updates.md).
# No sudo: it edits only the invoking user's crontab, and is idempotent (the
# entry ends with "# team24-retrain:<container>" and is replaced, never duplicated).
#
#     bash deploy/install_retrain.sh                      # daily, 11:30 UTC
#     bash deploy/install_retrain.sh --dry-run            # print the new crontab + next runs, change nothing
#     bash deploy/install_retrain.sh --uninstall
#     bash deploy/install_retrain.sh --every-days 2 --offset 1 --time 11:30
#     bash deploy/install_retrain.sh --extra "--num-messages 10000000"
#
# Options:
#     --time HH:MM       start time in UTC (default 11:30). The daily profile refresh
#                        (`30 5` local = 10:30 UTC under EST) must be over by then; the
#                        run also waits up to an hour for its lock before skipping.
#     --every-days N     run every N days (default 1). Implemented as a daily cron entry
#                        that only fires when (days since 1970-01-01 UTC) % N == OFFSET,
#                        so the spacing stays exact across month ends (a `*/N` day-of-month
#                        field restarts every month).
#     --offset K         which residue to run on, 0 <= K < N (default 0); --dry-run lists
#                        the next dates so you can pick the one you want.
#     --port PORT        production port the update swaps (default 8082)
#     --container NAME   live app container (default team24-rec-<port>); also the entry's tag
#     --data-dir DIR     TEAM24_DATA_DIR for the run (default $TEAM24_DATA_DIR, else ~/team24-data)
#     --allow-during-experiment
#                        bake that flag into the cron command: the update then deploys
#                        while an experiment runs and carries its EXPERIMENT_* env over
#                        unchanged (for an experiment designed to span scheduled updates,
#                        e.g. E2; see docs/m3/model_updates.md). Default: refuse.
#     --extra "ARGS"     extra arguments for retrain_and_deploy.sh (e.g. "--num-messages 10000000")
#     --uninstall        remove the entry
#     --dry-run          print the resulting crontab instead of installing it
#
# A run during a running experiment still trains, gates and promotes, but does not
# deploy (exit 7) until the experiment's registered horizon has passed, unless
# --allow-during-experiment is baked in. An experiment that has ended is dropped
# by the next deploy (its EXPERIMENT_* env is not carried over).
#
# Time zone: cron uses the machine's local time. The UTC time is converted with
# today's offset (America/New_York: EST, UTC-5 since 2026-11-01, so 11:30 UTC is
# written as 06:30); rerun this script after a daylight-saving change.
#
# Logs: <data>/logs/retrain_cron.log (cron output) and <data>/logs/retrain_<stamp>.log
# per run; each run's evidence is <data>/updates/<stamp>/.
#
# CRONTAB=<command> replaces `crontab` (tests use a fake that edits a file).
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRONTAB="${CRONTAB:-crontab}"
AT=11:30 EVERY=1 OFFSET=0 PORT=8082 CONTAINER="" DATA="" EXTRA="" UNINSTALL=0 DRY_RUN=0 ALLOW=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --time) AT="$2"; shift 2 ;;
        --every-days) EVERY="$2"; shift 2 ;;
        --offset) OFFSET="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --container) CONTAINER="$2"; shift 2 ;;
        --data-dir) DATA="$2"; shift 2 ;;
        --extra) EXTRA="$2"; shift 2 ;;
        --allow-during-experiment) ALLOW=1; shift ;;
        --uninstall) UNINSTALL=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "ERROR: unknown option $1" >&2; exit 2 ;;
    esac
done
[[ "$AT" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "ERROR: --time must be HH:MM (UTC)" >&2; exit 2; }
[[ "$EVERY" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --every-days must be a positive integer" >&2; exit 2; }
[[ "$OFFSET" =~ ^[0-9]+$ && "$OFFSET" -lt "$EVERY" ]] || { echo "ERROR: --offset must be an integer in [0, --every-days)" >&2; exit 2; }
[[ "$PORT" =~ ^[0-9]+$ ]] || { echo "ERROR: --port must be an integer" >&2; exit 2; }
[[ -n "$CONTAINER" ]] || CONTAINER="team24-rec-$PORT"
[[ "$CONTAINER" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "ERROR: bad container name $CONTAINER" >&2; exit 2; }
# A newline or a % in --extra would end or split the crontab line.
[[ "$EXTRA" != *$'\n'* && "$EXTRA" != *%* ]] || { echo "ERROR: --extra may not contain a newline or %" >&2; exit 2; }
if [[ -z "$DATA" ]]; then DATA="${TEAM24_DATA_DIR:-}"; fi
if [[ -z "$DATA" && -d "$HOME/team24-data" ]]; then DATA="$HOME/team24-data"; fi
[[ -n "$DATA" ]] || { echo "ERROR: no data dir: pass --data-dir or set TEAM24_DATA_DIR" >&2; exit 2; }
[[ "$ALLOW" -eq 0 ]] || EXTRA="--allow-during-experiment${EXTRA:+ $EXTRA}"
TAG="# team24-retrain:$CONTAINER"

LOCAL="$(date -d "$(date -u +%F) $AT UTC" +'%-M %-H')"
read -r MIN HOUR <<< "$LOCAL"

PY="$(command -v "${PYTHON:-python3}" || echo python3)"
ENV_PREFIX="PATH=/usr/local/bin:/usr/bin:/bin TEAM24_DATA_DIR=$(printf '%q' "$DATA") PYTHON=$(printf '%q' "$PY") "
# The deploy lock lives in XDG_RUNTIME_DIR, which cron doesn't set: pass the same
# directory as the watchdog's cron line, so the watchdog sees the scheduled deploy
# in progress and leaves its containers alone during the blue/green switch.
[[ -z "${XDG_RUNTIME_DIR:-}" ]] || ENV_PREFIX+="XDG_RUNTIME_DIR=$(printf '%q' "$XDG_RUNTIME_DIR") "
WHEN=""
if [[ "$EVERY" -gt 1 ]]; then
    # % is special in crontab lines, hence the backslash.
    WHEN="[ \$(( \$(date -u +\\%s) / 86400 % $EVERY )) -eq $OFFSET ] && "
fi
LOGS="$(printf '%q' "$DATA")/logs"
LINE="$MIN $HOUR * * * ${WHEN}cd $(printf '%q' "$REPO") && mkdir -p $LOGS && ${ENV_PREFIX}/bin/bash scripts/retrain_and_deploy.sh --port $PORT${EXTRA:+ $EXTRA} >> $LOGS/retrain_cron.log 2>&1 $TAG"

CURRENT="$($CRONTAB -l 2>/dev/null || true)"
KEPT="$(printf '%s\n' "$CURRENT" | awk -v tag="$TAG" 'substr($0, length($0) - length(tag) + 1) != tag' | sed '/^$/d')"
if [[ "$UNINSTALL" == "1" ]]; then
    NEW="$KEPT"
else
    NEW="$(printf '%s\n%s\n' "$KEPT" "$LINE" | sed '/^$/d')"
fi

next_runs() {  # the next three run dates (UTC), from now
    local now day n=0 d
    now="$(date -u +%s)"; day=$(( now / 86400 ))
    for d in $(seq "$day" $(( day + 3 * EVERY + 1 ))); do
        [[ $(( d % EVERY )) -eq "$OFFSET" ]] || continue
        local t=$(( d * 86400 + 10#${AT%%:*} * 3600 + 10#${AT##*:} * 60 ))
        [[ "$t" -gt "$now" ]] || continue
        date -u -d "@$t" +'#   %F %H:%M UTC'
        n=$(( n + 1 )); [[ "$n" -lt 3 ]] || break
    done
}

if [[ "$DRY_RUN" == "1" ]]; then
    echo "# crontab after $([[ "$UNINSTALL" == 1 ]] && echo uninstall || echo install) (dry run, not written):"
    printf '%s\n' "$NEW"
    if [[ "$UNINSTALL" != "1" ]]; then
        echo "# $AT UTC = $(printf '%02d:%02d' "$HOUR" "$MIN") local ($(date +%Z)); every $EVERY day(s), residue $OFFSET"
        echo "# next runs:"; next_runs
    fi
    exit 0
fi
if [[ -z "$NEW" ]]; then
    $CRONTAB -r 2>/dev/null || true
else
    printf '%s\n' "$NEW" | $CRONTAB -
fi
if [[ "$UNINSTALL" == "1" ]]; then
    echo "Removed the retrain entry for $CONTAINER (if there was one)."
else
    echo "Installed: $LINE"
    echo "($AT UTC = $(printf '%02d:%02d' "$HOUR" "$MIN") $(date +%Z)). Check: ls -t $DATA/updates | head; tail $DATA/logs/retrain_cron.log"
fi
