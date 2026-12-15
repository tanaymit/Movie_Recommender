#!/usr/bin/env bash
#
# Keep the serving containers up: start any that are stopped, restart any
# that Docker reports unhealthy for N consecutive checks.
#
# Docker's restart policy only acts when the process exits on its own. It
# does nothing for
#   - a container stopped from outside with `docker kill` or `docker stop`
#     (Docker treats both as a manual stop; an OOM kill or a crash is an exit
#     and is restarted): it stays "exited" until someone starts it
#   - a container whose HEALTHCHECK fails (e.g. /health "degraded", or a
#     hung worker): it keeps running and keeps answering badly
# This script handles both. Install it with deploy/install_watchdog.sh (a
# user crontab entry, every minute), or by hand:
#
#   * * * * * cd /path/to/repo && deploy/watchdog.sh team24-rec-8082,team24-edge-8082 4 >> logs/watchdog.log 2>&1
#
# Arguments: <container>[,<container>...] [failing-streak threshold, default
# 4] [min seconds between health restarts of one container, default 600].
# The rate limit stops a restart loop when the cause is the model bundle
# itself (a restart can't fix that; redeploy). Starting a stopped container
# is not rate-limited.
#
# Skipped: a container whose deploy lock is held (scripts/deploy_docker.sh
# stops and renames containers on purpose), and every container while
# $STATE/pause exists (`touch ~/.local/state/team24-watchdog/pause` before
# stopping the service deliberately). Prints only when it acts.
# Exit status: 0 nothing to do or acted, 1 a container is missing or a start
# or restart failed.
#
set -uo pipefail

NAMES="${1:?usage: watchdog.sh <container>[,<container>...] [threshold] [min-interval-s]}"
THRESHOLD="${2:-4}"
MIN_INTERVAL="${3:-600}"
STATE="${WATCHDOG_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/team24-watchdog}"
LOCK_DIR="${XDG_RUNTIME_DIR:-/tmp}"
mkdir -p "$STATE"

if command docker info >/dev/null 2>&1; then
    docker() { command docker "$@"; }
else
    docker() { sg docker -c "$(printf '%q ' docker "$@")"; }
fi

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
[[ -e "$STATE/pause" ]] && exit 0

deploying() {  # a deploy holds this container's lock
    local lock="$LOCK_DIR/team24-deploy-$1.lock"
    [[ -e "$lock" ]] || return 1
    ! flock -n "$lock" true 2>/dev/null
}

check() {
    local name="$1" info state health streak
    if deploying "$name"; then
        return 0
    fi
    info="$(docker inspect -f '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}} {{.State.Health.FailingStreak}}{{else}}none 0{{end}}' "$name" 2>/dev/null)" \
        || { echo "$(now) $name: no such container"; return 1; }
    read -r state health streak <<< "$info"

    case "$state" in
        exited|created)
            echo "$(now) $name: $state; starting it"
            docker start "$name" >/dev/null || { echo "$(now) $name: start FAILED"; return 1; }
            echo "$(now) $name: started"
            return 0 ;;
        paused)
            echo "$(now) $name: paused; unpausing it"
            docker unpause "$name" >/dev/null || return 1
            return 0 ;;
        running) ;;
        *) return 0 ;;  # restarting / removing: Docker is already on it
    esac

    if [[ "$health" != "unhealthy" || "$streak" -lt "$THRESHOLD" ]]; then
        return 0
    fi
    local last_file="$STATE/$name.last_restart" last
    last="$(cat "$last_file" 2>/dev/null || echo 0)"
    if (( $(date +%s) - last < MIN_INTERVAL )); then
        echo "$(now) $name: unhealthy (streak $streak) but restarted $(( $(date +%s) - last ))s ago; not restarting again"
        return 0
    fi
    echo "$(now) $name: unhealthy for $streak checks; last health output:"
    docker inspect -f '{{range .State.Health.Log}}{{.Output}}{{end}}' "$name" | tail -c 500 || true
    date +%s > "$last_file"
    docker restart -t 20 "$name" >/dev/null || { echo "$(now) $name: restart FAILED"; return 1; }
    echo "$(now) $name: restarted"
}

rc=0
IFS=',' read -r -a CONTAINERS <<< "$NAMES"
for c in "${CONTAINERS[@]}"; do
    [[ -n "$c" ]] && { check "$c" || rc=1; }
done
exit "$rc"
