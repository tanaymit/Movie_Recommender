#!/usr/bin/env bash
#
# Incident response drill (M3 task 11).
#
# Deliberately stops the app container to prove that monitoring detects the
# fault, that an alert reaches a person, and that the service recovers. The
# nginx edge keeps answering graders with the popular list throughout, so the
# graded availability window is not harmed -- that is what makes this drill
# safe to run on a production service that is being graded continuously.
#
# What it does, in order:
#   1. records a baseline (containers, /health, grader success, active alerts)
#   2. creates the watchdog pause file, so the watchdog cannot restart the
#      container before the AppDown alert's 2-minute "for:" clause elapses
#   3. stops ONLY team24-rec-8082 (never the edge, never monitoring)
#   4. polls Prometheus and Alertmanager until AppDown fires, recording the
#      exact detection timestamp
#   5. removes the pause file and lets the watchdog recover the container
#      (falling back to an explicit `docker start` if the watchdog is slow)
#   6. polls until /health is ok again and the alert resolves
#   7. writes a machine-readable timeline to the evidence directory
#
# Safety:
#   - The pause file is removed by an EXIT trap, so it is removed on success,
#     on failure, and on Ctrl-C. "Never leave the pause file in place" is
#     enforced by the script, not by the operator remembering.
#   - Refuses to run inside the 05:15-08:00 EST quiet window (the profile
#     refresh and the scheduled retrain run then), unless --force is given.
#   - Refuses to run if the app is already unhealthy: a drill on a service
#     that is already broken measures nothing and risks a real outage.
#   - Touches no monitoring container, runs no deploy, runs no retrain.
#
# Usage:
#   bash scripts/incident_drill.sh [--dry-run] [--force] [--timeout-s 420]
#                                  [--evidence-dir DIR]
#
# --dry-run performs every read-only check and prints the plan without
# stopping anything, so the whole path can be rehearsed safely.
#
# Requires docker access and write access to the watchdog state directory.
# On our VM the `docker` group has specific members, and the watchdog state
# directory lives in another user's home, so there are two ways to run this:
#
#   as a docker-group user (, owns the state dir):
#       bash scripts/incident_drill.sh
#
#   as any other sudoer (e.g. tanaymit), which is why --sudo exists:
#       bash scripts/incident_drill.sh --sudo \
#            --state-dir /path/to/state/team24-watchdog
#
# --sudo runs the docker commands and the pause-file writes through `sudo -n`,
# so prime the credential first with a plain `sudo -v`. It is a drill-only
# convenience; normal deploys never need it.

set -uo pipefail

DRY_RUN=0
FORCE=0
USE_SUDO=0
TIMEOUT_S=420
EVIDENCE_DIR="${EVIDENCE_DIR:-$HOME/team24-data/evidence/drill}"
APP="${APP_CONTAINER:-team24-rec-8082}"
EDGE="${EDGE_CONTAINER:-team24-edge-8082}"
HEALTH_URL="${HEALTH_URL:-http://localhost:8082/health}"
# What a grader hits. Derived from HEALTH_URL so overriding one endpoint for a
# test or a non-default port cannot leave the probe pointing somewhere else.
EDGE_BASE_URL="${EDGE_BASE_URL:-${HEALTH_URL%/health}}"
PROM="${PROM_URL:-http://127.0.0.1:9090}"
ALERTMANAGER="${ALERTMANAGER_URL:-http://127.0.0.1:9093}"
# The watchdog's own default. Override when the watchdog cron runs as another
# user (the state dir then lives under that user's home).
WATCHDOG_STATE_DIR="${WATCHDOG_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/team24-watchdog}"
WATCHDOG_STATE_DIR_OVERRIDE=""
# Poll intervals. Overridable so the test suite can drive the whole flow
# without sleeping for minutes; production uses the defaults.
POLL_ALERT_S="${POLL_ALERT_S:-15}"
POLL_RECOVER_S="${POLL_RECOVER_S:-10}"
WATCHDOG_GRACE_S="${WATCHDOG_GRACE_S:-120}"
HEALTH_GRACE_S="${HEALTH_GRACE_S:-180}"
RESOLVE_GRACE_S="${RESOLVE_GRACE_S:-300}"
# After AppDown fires, keep the app down until Alertmanager has actually sent
# a notification (its group_wait is 30 s). The first drill (2026-11-18 02:15 UTC)
# recovered the instant the alert fired, so it resolved before group_wait and
# never reached Slack.
NOTIFY_WAIT_S="${NOTIFY_WAIT_S:-150}"
POLL_NOTIFY_S="${POLL_NOTIFY_S:-5}"

while (( $# )); do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --force) FORCE=1; shift ;;
        --sudo) USE_SUDO=1; shift ;;
        --state-dir) WATCHDOG_STATE_DIR_OVERRIDE="${2:?--state-dir needs a path}"; shift 2 ;;
        --timeout-s) TIMEOUT_S="${2:?--timeout-s needs a value}"; shift 2 ;;
        --evidence-dir) EVIDENCE_DIR="${2:?--evidence-dir needs a value}"; shift 2 ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[[ -n "$WATCHDOG_STATE_DIR_OVERRIDE" ]] && WATCHDOG_STATE_DIR="$WATCHDOG_STATE_DIR_OVERRIDE"

# ---------------------------------------------------------------- helpers ---

# Use docker directly when we are in the docker group, otherwise go through
# sg(1). Same shape as deploy/watchdog.sh, so the drill works in both setups.
if (( USE_SUDO )); then
    # -n: never prompt. Run `sudo -v` once before the drill so the credential
    # is cached; a drill must not block on a password prompt mid-outage.
    docker() { command sudo -n docker "$@"; }
    pause_touch() { command sudo -n touch "$PAUSE_FILE"; }
    pause_remove() { command sudo -n rm -f "$PAUSE_FILE"; }
    state_dir_writable() { command sudo -n test -w "$WATCHDOG_STATE_DIR"; }
elif command docker info >/dev/null 2>&1; then
    docker() { command docker "$@"; }
    pause_touch() { touch "$PAUSE_FILE"; }
    pause_remove() { rm -f "$PAUSE_FILE"; }
    state_dir_writable() { [[ -w "$WATCHDOG_STATE_DIR" ]]; }
else
    docker() { sg docker -c "$(printf '%q ' docker "$@")"; }
    pause_touch() { touch "$PAUSE_FILE"; }
    pause_remove() { rm -f "$PAUSE_FILE"; }
    state_dir_writable() { [[ -w "$WATCHDOG_STATE_DIR" ]]; }
fi

now_utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
now_epoch() { date +%s; }
log() { printf '%s  %s\n' "$(now_utc)" "$*" | tee -a "$LOG_FILE" >&2; }
die() { log "FATAL: $*"; exit 1; }

# Prometheus instant query -> first sample value, or the empty string.
promq() {
    curl -sS --max-time 15 --get --data-urlencode "query=$1" "$PROM/api/v1/query" 2>/dev/null \
        | python3 -c '
import sys, json
try:
    r = json.load(sys.stdin)["data"]["result"]
except Exception:
    sys.exit(0)
print(r[0]["value"][1] if r else "")
' 2>/dev/null
}

# Total notifications Alertmanager has sent (all integrations), or the empty
# string when its /metrics cannot be read (then the delivery wait is skipped).
notifications_sent() {
    curl -sS --max-time 10 "$ALERTMANAGER/metrics" 2>/dev/null \
        | awk '/^alertmanager_notifications_total\{/ {s += $2; n++} END {if (n) printf "%d", s}'
}

# Names of alerts currently firing in Alertmanager, one per line.
firing_alerts() {
    curl -sS --max-time 15 "$ALERTMANAGER/api/v2/alerts?active=true&silenced=false&inhibited=false" 2>/dev/null \
        | python3 -c '
import sys, json
try:
    alerts = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for a in alerts:
    if a.get("status", {}).get("state") == "active":
        print(a.get("labels", {}).get("alertname", ""))
' 2>/dev/null
}

# State of one Prometheus alerting rule: inactive | pending | firing.
rule_state() {
    curl -sS --max-time 15 "$PROM/api/v1/rules" 2>/dev/null | python3 -c '
import sys, json
want = sys.argv[1]
try:
    groups = json.load(sys.stdin)["data"]["groups"]
except Exception:
    sys.exit(0)
for g in groups:
    for r in g.get("rules", []):
        if r.get("name") == want:
            print(r.get("state", ""))
            sys.exit(0)
' "$1" 2>/dev/null
}

container_state() { docker inspect -f '{{.State.Status}}' "$1" 2>/dev/null || echo "missing"; }

health_status() {
    curl -sS --max-time 5 "$HEALTH_URL" 2>/dev/null \
        | python3 -c 'import sys,json; print(json.load(sys.stdin).get("status",""))' 2>/dev/null
}

# What a grader sees: the edge must keep returning 200 even while the app is
# down. A non-200 here during the drill is the one outcome that would mean we
# should abort and recover immediately.
edge_probe() {
    curl -sS -o /dev/null -w '%{http_code}' --max-time "${EDGE_PROBE_TIMEOUT_S:-10}" \
        "$EDGE_BASE_URL/recommend/${1:-1}" 2>/dev/null || echo "000"
}

grader_success_7d() {
    promq 'sum(increase(team24_kafka_recommendation_requests_total{status="200"}[7d])) / sum(increase(team24_kafka_recommendation_requests_total[7d])) * 100'
}

# EST quiet window 05:15-08:00: the profile refresh (05:30) and the scheduled
# retrain + deploy (06:30, ~60 min) run then.
in_quiet_window() {
    local hm
    hm="$(TZ=America/New_York date +%H%M)"
    (( 10#$hm >= 515 && 10#$hm < 800 ))
}

# ------------------------------------------------------------------ setup ---

mkdir -p "$EVIDENCE_DIR" || { echo "cannot create $EVIDENCE_DIR" >&2; exit 1; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$EVIDENCE_DIR/$STAMP"
mkdir -p "$RUN_DIR"
LOG_FILE="$RUN_DIR/drill.log"
: > "$LOG_FILE"

PAUSE_FILE="$WATCHDOG_STATE_DIR/pause"
PAUSE_CREATED_BY_US=0

# The one invariant that matters: if the pause file is left behind, nothing
# restarts the app on the next fault. This trap runs on success, on error and
# on SIGINT/SIGTERM.
cleanup() {
    local rc=$?
    if (( PAUSE_CREATED_BY_US )); then
        if pause_remove 2>/dev/null; then
            log "cleanup: watchdog pause file removed"
        else
            log "cleanup: FAILED to remove $PAUSE_FILE -- REMOVE IT BY HAND NOW"
        fi
        PAUSE_CREATED_BY_US=0
    fi
    if [[ -e "$PAUSE_FILE" ]]; then
        log "cleanup: WARNING pause file still present at $PAUSE_FILE"
    fi
    # Last resort: never end a drill with the app stopped.
    if (( ! DRY_RUN )) && [[ "$(container_state "$APP")" != "running" ]]; then
        log "cleanup: $APP is not running; starting it"
        docker start "$APP" >/dev/null 2>&1 && log "cleanup: $APP started"
    fi
    log "drill finished with status $rc; evidence in $RUN_DIR"
    exit "$rc"
}
trap cleanup EXIT INT TERM

log "=== incident response drill (M3 task 11) ==="
log "evidence dir: $RUN_DIR"
log "app=$APP edge=$EDGE dry_run=$DRY_RUN sudo=$USE_SUDO"
log "watchdog state dir: $WATCHDOG_STATE_DIR"
log "health=$HEALTH_URL edge=$EDGE_BASE_URL prom=$PROM alertmanager=$ALERTMANAGER"

# ------------------------------------------------------- pre-flight checks ---

if in_quiet_window && (( ! FORCE )); then
    die "inside the 05:15-08:00 EST quiet window; wait, or pass --force"
fi

if (( USE_SUDO )); then
    command sudo -n true 2>/dev/null \
        || die "--sudo needs a cached credential: run 'sudo -v', type your password, then re-run the drill"
    log "pre-flight: using sudo for docker and the pause file"
fi
docker version >/dev/null 2>&1 \
    || die "no docker access. The docker group here is dgarodia,vchiang2; pass --sudo, or have one of them run it."

for c in "$APP" "$EDGE"; do
    state="$(container_state "$c")"
    log "pre-flight: $c is $state"
    [[ "$state" == "running" ]] || die "$c is not running ($state); fix production before drilling"
done

if [[ -e "$PAUSE_FILE" ]]; then
    die "a watchdog pause file already exists at $PAUSE_FILE -- someone else is doing maintenance; stop and coordinate"
fi

if [[ ! -d "$WATCHDOG_STATE_DIR" ]]; then
    die "watchdog state dir $WATCHDOG_STATE_DIR does not exist; set WATCHDOG_STATE_DIR to the watchdog owner's path"
fi
if ! state_dir_writable; then
    die "cannot write $WATCHDOG_STATE_DIR (owned by the watchdog user). Run as that user, or pass --sudo (after a plain 'sudo -v')."
fi

BASELINE_HEALTH="$(health_status)"
log "pre-flight: /health reports '${BASELINE_HEALTH:-unreachable}'"
[[ "$BASELINE_HEALTH" == "ok" ]] || die "app health is '${BASELINE_HEALTH:-unreachable}', not ok; do not drill a service that is already degraded"

BASELINE_EDGE="$(edge_probe 1)"
BASELINE_SUCCESS="$(grader_success_7d)"
BASELINE_ALERTS="$(firing_alerts | sort | paste -sd, -)"
BASELINE_NOTIFIED="$(notifications_sent)"
BASELINE_UP="$(promq 'up{job="recommender"}')"
log "pre-flight: edge probe HTTP $BASELINE_EDGE, grader 7d success ${BASELINE_SUCCESS:-unknown}%"
log "pre-flight: up{job=recommender}=${BASELINE_UP:-unknown}, alerts firing now: ${BASELINE_ALERTS:-none}"

docker ps --format '{{.Names}}\t{{.Status}}' > "$RUN_DIR/containers_before.txt" 2>&1 || true
curl -sS --max-time 5 "$HEALTH_URL" > "$RUN_DIR/health_before.json" 2>&1 || true

if (( DRY_RUN )); then
    log "dry run: all pre-flight checks passed. Would now pause the watchdog, stop $APP,"
    log "dry run: wait for AppDown, then remove the pause and confirm recovery."
    log "dry run: nothing was changed."
    exit 0
fi

# ------------------------------------------------------------- break it ----

log "step 1/5: creating watchdog pause file (so it cannot restart the app before AppDown fires)"
pause_touch || die "could not create $PAUSE_FILE"
PAUSE_CREATED_BY_US=1
log "step 1/5: pause file created"

log "step 2/5: stopping $APP (the edge stays up and keeps serving graders)"
T_STOP_EPOCH="$(now_epoch)"
T_STOP="$(now_utc)"
docker stop "$APP" >/dev/null || die "docker stop $APP failed"
log "step 2/5: $APP stopped at $T_STOP (state: $(container_state "$APP"))"

# Confirm immediately that graders are unaffected. If the edge is NOT serving
# the fallback, this stops being a safe drill and we recover at once.
EDGE_DURING="$(edge_probe 2)"
log "step 2/5: edge probe while the app is down: HTTP $EDGE_DURING"
if [[ "$EDGE_DURING" != "200" ]]; then
    log "step 2/5: edge is NOT serving the fallback -- aborting the drill and recovering now"
    pause_remove && PAUSE_CREATED_BY_US=0
    docker start "$APP" >/dev/null 2>&1
    die "edge fallback did not answer 200 (got $EDGE_DURING); graded traffic was at risk"
fi

# ------------------------------------------------- wait for the detection ---

log "step 3/5: waiting for AppDown to fire (its 'for:' clause is 2 min; Prometheus scrapes every ~15 s)"
T_DETECT=""
T_DETECT_EPOCH=""
T_PENDING=""
T_PENDING_EPOCH=""
DETECTED_BY=""
EDGE_PROBES_OK=1
EDGE_PROBES_TOTAL=1
deadline=$(( T_STOP_EPOCH + TIMEOUT_S ))
while (( $(now_epoch) < deadline )); do
    alerts="$(firing_alerts | sort -u | paste -sd, -)"
    rs="$(rule_state AppDown)"
    # Record the first moment the rule leaves "inactive": the pending->firing
    # delay is the alert's own "for:" clause, not detection latency.
    if [[ -z "$T_PENDING" && -n "$rs" && "$rs" != "inactive" ]]; then
        T_PENDING="$(now_utc)"
        T_PENDING_EPOCH="$(now_epoch)"
        log "step 3/5: Prometheus rule AppDown entered '$rs' at $T_PENDING ($(( T_PENDING_EPOCH - T_STOP_EPOCH ))s after the stop)"
    fi
    if grep -qE '(^|,)(AppDown|RecommenderDown)(,|$)' <<< "${alerts:-}"; then
        T_DETECT="$(now_utc)"
        T_DETECT_EPOCH="$(now_epoch)"
        DETECTED_BY="$alerts"
        log "step 3/5: ALERT FIRING in Alertmanager at $T_DETECT -> $alerts"
        log "step 3/5: detection took $(( T_DETECT_EPOCH - T_STOP_EPOCH )) s from the stop"
        break
    fi
    code="$(edge_probe $(( RANDOM % 1000 + 1 )))"
    EDGE_PROBES_TOTAL=$(( EDGE_PROBES_TOTAL + 1 ))
    [[ "$code" == "200" ]] && EDGE_PROBES_OK=$(( EDGE_PROBES_OK + 1 ))
    log "step 3/5: waiting... $(( $(now_epoch) - T_STOP_EPOCH ))s elapsed, AppDown rule state='${rs:-unknown}', edge HTTP $code"
    sleep "$POLL_ALERT_S"
done

if [[ -z "$T_DETECT" ]]; then
    log "step 3/5: NO alert after ${TIMEOUT_S}s -- this is itself a finding (record it); recovering now"
fi

# Delivery: wait (app still down) until Alertmanager's notification counter
# moves past its pre-drill value, i.e. the alert left for Slack / e-mail.
T_NOTIFIED=""
T_NOTIFIED_EPOCH=""
if [[ -n "$T_DETECT" && -n "$BASELINE_NOTIFIED" ]]; then
    log "step 3/5: keeping the app down until Alertmanager sends the notification (group_wait 30 s, max ${NOTIFY_WAIT_S} s)"
    ndeadline=$(( $(now_epoch) + NOTIFY_WAIT_S ))
    while (( $(now_epoch) < ndeadline )); do
        sent="$(notifications_sent)"
        if [[ -n "$sent" ]] && (( sent > BASELINE_NOTIFIED )); then
            T_NOTIFIED="$(now_utc)"
            T_NOTIFIED_EPOCH="$(now_epoch)"
            log "step 3/5: NOTIFICATION SENT at $T_NOTIFIED (Alertmanager notifications $BASELINE_NOTIFIED -> $sent)"
            break
        fi
        sleep "$POLL_NOTIFY_S"
    done
    [[ -n "$T_NOTIFIED" ]] || log "step 3/5: no notification left Alertmanager within ${NOTIFY_WAIT_S} s -- a finding; recovering now"
elif [[ -n "$T_DETECT" ]]; then
    log "step 3/5: Alertmanager /metrics unreadable; cannot confirm delivery (check Slack by hand)"
fi

curl -sS --max-time 15 "$ALERTMANAGER/api/v2/alerts" > "$RUN_DIR/alertmanager_during.json" 2>&1 || true
curl -sS --max-time 15 "$PROM/api/v1/rules" > "$RUN_DIR/prometheus_rules_during.json" 2>&1 || true

# ------------------------------------------------------------- recover ----

log "step 4/5: removing the watchdog pause file; the watchdog should start the app within ~1 min"
T_RECOVER_START="$(now_utc)"
pause_remove || log "step 4/5: WARNING could not remove $PAUSE_FILE"
PAUSE_CREATED_BY_US=0
[[ -e "$PAUSE_FILE" ]] && die "pause file still present after rm -- remove it by hand immediately"
log "step 4/5: pause file removed at $T_RECOVER_START"

T_RUNNING=""
T_RUNNING_EPOCH=""
RECOVERED_BY="watchdog"
deadline=$(( $(now_epoch) + WATCHDOG_GRACE_S ))
while (( $(now_epoch) < deadline )); do
    if [[ "$(container_state "$APP")" == "running" ]]; then
        T_RUNNING="$(now_utc)"; T_RUNNING_EPOCH="$(now_epoch)"
        log "step 4/5: watchdog started $APP at $T_RUNNING"
        break
    fi
    sleep "$POLL_RECOVER_S"
done
if [[ -z "$T_RUNNING" ]]; then
    log "step 4/5: watchdog did not start it within ${WATCHDOG_GRACE_S} s; starting it by hand (also a finding)"
    RECOVERED_BY="manual docker start"
    docker start "$APP" >/dev/null || die "docker start $APP failed -- PRODUCTION IS DOWN, escalate now"
    T_RUNNING="$(now_utc)"; T_RUNNING_EPOCH="$(now_epoch)"
fi

log "step 5/5: waiting for /health to report ok and the alert to resolve"
T_HEALTHY=""
T_HEALTHY_EPOCH=""
deadline=$(( $(now_epoch) + HEALTH_GRACE_S ))
while (( $(now_epoch) < deadline )); do
    if [[ "$(health_status)" == "ok" ]]; then
        T_HEALTHY="$(now_utc)"; T_HEALTHY_EPOCH="$(now_epoch)"
        log "step 5/5: /health is ok again at $T_HEALTHY"
        break
    fi
    sleep "$POLL_RECOVER_S"
done
[[ -n "$T_HEALTHY" ]] || log "step 5/5: WARNING /health did not report ok within ${HEALTH_GRACE_S} s -- investigate"

T_RESOLVED=""
deadline=$(( $(now_epoch) + RESOLVE_GRACE_S ))
while (( $(now_epoch) < deadline )); do
    alerts="$(firing_alerts | sort -u | paste -sd, -)"
    if ! grep -qE '(^|,)(AppDown|RecommenderDown)(,|$)' <<< "${alerts:-}"; then
        T_RESOLVED="$(now_utc)"
        log "step 5/5: AppDown/RecommenderDown no longer firing at $T_RESOLVED"
        break
    fi
    log "step 5/5: alert still firing (${alerts}); waiting for it to resolve"
    sleep "$POLL_ALERT_S"
done
[[ -n "$T_RESOLVED" ]] || log "step 5/5: alert had not resolved within ${RESOLVE_GRACE_S} s (it resolves on the next evaluations)"

# ----------------------------------------------------------- evidence ----

docker ps --format '{{.Names}}\t{{.Status}}' > "$RUN_DIR/containers_after.txt" 2>&1 || true
curl -sS --max-time 5 "$HEALTH_URL" > "$RUN_DIR/health_after.json" 2>&1 || true
curl -sS --max-time 15 "$ALERTMANAGER/api/v2/alerts" > "$RUN_DIR/alertmanager_after.json" 2>&1 || true
FINAL_SUCCESS="$(grader_success_7d)"
FINAL_EDGE="$(edge_probe 3)"

detect_s=""; [[ -n "$T_DETECT_EPOCH" ]] && detect_s=$(( T_DETECT_EPOCH - T_STOP_EPOCH ))
pending_s=""; [[ -n "$T_PENDING_EPOCH" ]] && pending_s=$(( T_PENDING_EPOCH - T_STOP_EPOCH ))
notified_s=""; [[ -n "$T_NOTIFIED_EPOCH" ]] && notified_s=$(( T_NOTIFIED_EPOCH - T_STOP_EPOCH ))
running_s=""; [[ -n "$T_RUNNING_EPOCH" ]] && running_s=$(( T_RUNNING_EPOCH - T_STOP_EPOCH ))
healthy_s=""; [[ -n "$T_HEALTHY_EPOCH" ]] && healthy_s=$(( T_HEALTHY_EPOCH - T_STOP_EPOCH ))

python3 - "$RUN_DIR/timeline.json" <<PY
import json, sys
json.dump({
    "drill": "planned app-container outage (M3 task 11)",
    "run_id": "$STAMP",
    "app_container": "$APP",
    "edge_container": "$EDGE",
    "timeline_utc": {
        "stopped": "$T_STOP",
        "rule_pending": "${T_PENDING}" or None,
        "alert_firing": "${T_DETECT}" or None,
        "notification_sent": "${T_NOTIFIED}" or None,
        "pause_removed": "$T_RECOVER_START",
        "container_running": "${T_RUNNING}" or None,
        "health_ok": "${T_HEALTHY}" or None,
        "alert_resolved": "${T_RESOLVED}" or None,
    },
    "durations_s": {
        "stop_to_rule_pending": ${pending_s:-None},
        "stop_to_alert": ${detect_s:-None},
        "stop_to_notification": ${notified_s:-None},
        "stop_to_container_running": ${running_s:-None},
        "stop_to_health_ok": ${healthy_s:-None},
    },
    "detected_by": "${DETECTED_BY}" or None,
    "recovered_by": "$RECOVERED_BY",
    "grader_impact": {
        "edge_http_before": "$BASELINE_EDGE",
        "edge_http_during_outage": "$EDGE_DURING",
        "edge_http_after": "$FINAL_EDGE",
        "edge_probes_during_outage": $EDGE_PROBES_TOTAL,
        "edge_probes_200_during_outage": $EDGE_PROBES_OK,
        "grader_success_7d_before_pct": "${BASELINE_SUCCESS}" or None,
        "grader_success_7d_after_pct": "${FINAL_SUCCESS}" or None,
    },
    "baseline_alerts_firing": "${BASELINE_ALERTS}" or None,
    "pause_file": "$PAUSE_FILE",
    "pause_file_left_behind": False,
}, open(sys.argv[1], "w"), indent=2)
PY

log "=== drill summary ==="
log "stopped at            : $T_STOP"
log "rule went pending at  : ${T_PENDING:-n/a}  (${pending_s:-n/a} s after the stop = scrape latency)"
log "alert fired at        : ${T_DETECT:-NEVER}  (${detect_s:-n/a} s after the stop = scrape + 120s for:)"
log "notification sent at  : ${T_NOTIFIED:-NOT CONFIRMED}  (${notified_s:-n/a} s after the stop)"
log "container running at  : ${T_RUNNING:-n/a}  (${running_s:-n/a} s after the stop, via $RECOVERED_BY)"
log "health ok at          : ${T_HEALTHY:-n/a}  (${healthy_s:-n/a} s after the stop)"
log "alert resolved at     : ${T_RESOLVED:-not yet}"
log "graders during outage : $EDGE_PROBES_OK/$EDGE_PROBES_TOTAL probes HTTP 200 via the edge"
log "grader 7d success     : ${BASELINE_SUCCESS:-?}% -> ${FINAL_SUCCESS:-?}%"
log "pause file present    : $( [[ -e "$PAUSE_FILE" ]] && echo YES-REMOVE-IT || echo no )"
log "evidence              : $RUN_DIR"
log "Next: screenshot the Slack alert and the Grafana panels for this window,"
log "then paste the timeline into docs/m3/incident_response.md."
