#!/usr/bin/env bash
#
# Install (or remove) the user crontab entry that runs deploy/watchdog.sh
# every minute for the app and edge containers of one public port. No sudo:
# it edits only the invoking user's crontab, and is idempotent (the entry is
# tagged "# team24-watchdog:<app name>" and replaced, never duplicated).
#
#     bash deploy/install_watchdog.sh                    # port 8082
#     bash deploy/install_watchdog.sh --dry-run          # print the new crontab, change nothing
#     bash deploy/install_watchdog.sh --uninstall
#     bash deploy/install_watchdog.sh --port 8092 --name t24-rec --edge-name t24-edge
#
# Options:
#     --port PORT        public port (default 8082); names default to
#                        team24-rec-<port> and team24-edge-<port>
#     --name NAME        app container name
#     --edge-name NAME   edge container name ("" to watch the app only)
#     --threshold N      unhealthy streak before a restart (default 4)
#     --min-interval S   seconds between health restarts (default 600)
#     --uninstall        remove the entry
#     --dry-run          print the resulting crontab instead of installing it
#
# CRONTAB=<command> replaces `crontab` (tests use a fake that edits a file).
# The watchdog logs only when it acts, to logs/watchdog.log in this repo.
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRONTAB="${CRONTAB:-crontab}"
PORT=8082 NAME="" EDGE_NAME="__default__" THRESHOLD=4 MIN_INTERVAL=600 UNINSTALL=0 DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --edge-name) EDGE_NAME="$2"; shift 2 ;;
        --threshold) THRESHOLD="$2"; shift 2 ;;
        --min-interval) MIN_INTERVAL="$2"; shift 2 ;;
        --uninstall) UNINSTALL=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "ERROR: unknown option $1" >&2; exit 2 ;;
    esac
done
NAME="${NAME:-team24-rec-$PORT}"
[[ "$EDGE_NAME" == "__default__" ]] && EDGE_NAME="team24-edge-$PORT"
for v in "$NAME" "$EDGE_NAME"; do
    [[ -z "$v" || "$v" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "ERROR: bad container name $v" >&2; exit 2; }
done
[[ "$THRESHOLD$MIN_INTERVAL" =~ ^[0-9]+$ ]] || { echo "ERROR: --threshold/--min-interval must be integers" >&2; exit 2; }
TAG="# team24-watchdog:$NAME"
TARGETS="$NAME${EDGE_NAME:+,$EDGE_NAME}"

# The deploy script's lock lives in XDG_RUNTIME_DIR, which cron doesn't set:
# pass the same directory so the watchdog sees a deploy in progress.
ENV_PREFIX=""
[[ -n "${XDG_RUNTIME_DIR:-}" ]] && ENV_PREFIX="XDG_RUNTIME_DIR=$(printf '%q' "$XDG_RUNTIME_DIR") "
LINE="* * * * * cd $(printf '%q' "$REPO") && mkdir -p logs && ${ENV_PREFIX}/bin/bash deploy/watchdog.sh $TARGETS $THRESHOLD $MIN_INTERVAL >> logs/watchdog.log 2>&1 $TAG"

CURRENT="$($CRONTAB -l 2>/dev/null || true)"
# Every line except our own entry (matched on the exact tag at line end).
KEPT="$(printf '%s\n' "$CURRENT" | awk -v tag="$TAG" 'substr($0, length($0) - length(tag) + 1) != tag' | sed '/^$/d')"
if [[ "$UNINSTALL" == "1" ]]; then
    NEW="$KEPT"
else
    NEW="$(printf '%s\n%s\n' "$KEPT" "$LINE" | sed '/^$/d')"
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo "# crontab after $([[ "$UNINSTALL" == 1 ]] && echo uninstall || echo install) (dry run, not written):"
    printf '%s\n' "$NEW"
    exit 0
fi
if [[ -z "$NEW" ]]; then
    $CRONTAB -r 2>/dev/null || true
else
    printf '%s\n' "$NEW" | $CRONTAB -
fi
if [[ "$UNINSTALL" == "1" ]]; then
    echo "Removed the watchdog entry for $NAME (if there was one)."
else
    echo "Installed: $LINE"
    echo "Pause it with: touch \${XDG_STATE_HOME:-~/.local/state}/team24-watchdog/pause"
fi
