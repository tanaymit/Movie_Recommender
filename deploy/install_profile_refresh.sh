#!/usr/bin/env bash
#
# Install (or remove) the user crontab entry that runs scripts/refresh_profiles.sh
# once a day, off-peak: 09:30 UTC (grader traffic is lowest 09:00-12:00 UTC).
# No sudo: it edits only the invoking user's crontab, and is idempotent (the
# entry ends with "# team24-profile-refresh:<container>" and is replaced,
# never duplicated).
#
#     bash deploy/install_profile_refresh.sh                  # 09:30 UTC
#     bash deploy/install_profile_refresh.sh --dry-run        # print the new crontab, change nothing
#     bash deploy/install_profile_refresh.sh --uninstall
#     bash deploy/install_profile_refresh.sh --time 10:15 --container team24-rec-8092
#
# Options:
#     --time HH:MM       start time in UTC (default 09:30)
#     --container NAME   app container whose logs list served users (default team24-rec-8082)
#     --dir DIR          profiles directory (default $TEAM24_PROFILES_DIR, else
#                        $TEAM24_DATA_DIR/profiles, else ~/team24-data/profiles)
#     --max-requests N   API request budget per run (default 3000)
#     --uninstall        remove the entry
#     --dry-run          print the resulting crontab instead of installing it
#
# Time zone: cron uses the machine's local time, and this VM is on
# America/New_York (EDT, UTC-4), so 09:30 UTC is written as 05:30. The
# conversion happens now, with today's offset: when daylight saving time
# ends the job runs at 10:30 UTC, still inside the quiet window and 45 minutes
# (the run's time limit) clear of its end; rerun this script to re-center it.
#
# CRONTAB=<command> replaces `crontab` (tests use a fake that edits a file).
# Output goes to logs/profile_refresh.log in this repo; each run also appends
# a JSON line to <profiles dir>/refresh.log.
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRONTAB="${CRONTAB:-crontab}"
AT=09:30 CONTAINER=team24-rec-8082 DIR="" MAX_REQUESTS="" UNINSTALL=0 DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --time) AT="$2"; shift 2 ;;
        --container) CONTAINER="$2"; shift 2 ;;
        --dir) DIR="$2"; shift 2 ;;
        --max-requests) MAX_REQUESTS="$2"; shift 2 ;;
        --uninstall) UNINSTALL=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "ERROR: unknown option $1" >&2; exit 2 ;;
    esac
done
[[ "$AT" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "ERROR: --time must be HH:MM (UTC)" >&2; exit 2; }
[[ "$CONTAINER" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "ERROR: bad container name $CONTAINER" >&2; exit 2; }
[[ -z "$MAX_REQUESTS" || "$MAX_REQUESTS" =~ ^[0-9]+$ ]] || { echo "ERROR: --max-requests must be an integer" >&2; exit 2; }
TAG="# team24-profile-refresh:$CONTAINER"

# UTC "HH:MM" today -> local "M H" for cron.
LOCAL="$(date -d "$(date -u +%F) $AT UTC" +'%-M %-H')"
read -r MIN HOUR <<< "$LOCAL"

ENV_PREFIX=""
[[ -n "${TEAM24_DATA_DIR:-}" ]] && ENV_PREFIX+="TEAM24_DATA_DIR=$(printf '%q' "$TEAM24_DATA_DIR") "
if [[ -n "$DIR" ]]; then ENV_PREFIX+="TEAM24_PROFILES_DIR=$(printf '%q' "$DIR") "
elif [[ -n "${TEAM24_PROFILES_DIR:-}" ]]; then ENV_PREFIX+="TEAM24_PROFILES_DIR=$(printf '%q' "$TEAM24_PROFILES_DIR") "; fi
ENV_PREFIX+="PROFILES_CONTAINER=$CONTAINER "
EXTRA=""
[[ -n "$MAX_REQUESTS" ]] && EXTRA=" --max-requests $MAX_REQUESTS"
LINE="$MIN $HOUR * * * cd $(printf '%q' "$REPO") && mkdir -p logs && ${ENV_PREFIX}/bin/bash scripts/refresh_profiles.sh$EXTRA >> logs/profile_refresh.log 2>&1 $TAG"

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
    [[ "$UNINSTALL" == "1" ]] || echo "# $AT UTC = $(printf '%02d:%02d' "$HOUR" "$MIN") local ($(date +%Z))"
    exit 0
fi
if [[ -z "$NEW" ]]; then
    $CRONTAB -r 2>/dev/null || true
else
    printf '%s\n' "$NEW" | $CRONTAB -
fi
if [[ "$UNINSTALL" == "1" ]]; then
    echo "Removed the profile-refresh entry for $CONTAINER (if there was one)."
else
    echo "Installed: $LINE"
    echo "($AT UTC = $(printf '%02d:%02d' "$HOUR" "$MIN") $(date +%Z)). Check: tail -n 3 <profiles dir>/refresh.log"
fi
