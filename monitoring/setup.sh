#!/bin/bash
# Create monitoring/.env on first run (random Grafana password, key path and
# uid of the key owner), check the rules and that alerts reach someone, then
# start or update the stack.
#   bash monitoring/setup.sh            # start / update
#   bash monitoring/setup.sh --no-start # only create .env
#   ALLOW_NO_NOTIFICATIONS=1 bash monitoring/setup.sh   # start without Slack/e-mail
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$DIR/.env"

if [ ! -f "$ENV_FILE" ]; then
    key="${KAFKA_TUNNEL_KEY:-$(cd "$DIR/.." && pwd)/mlip-tunnel-key}"
    [ -f "$key" ] || { echo "ERROR: SSH key not found at $key (set KAFKA_TUNNEL_KEY)"; exit 1; }
    pw="$(head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 24)"
    umask 077
    sed -e "s|^KAFKA_TUNNEL_KEY=.*|KAFKA_TUNNEL_KEY=$key|" \
        -e "s|^TUNNEL_UID=.*|TUNNEL_UID=$(stat -c %u "$key")|" \
        -e "s|^TUNNEL_GID=.*|TUNNEL_GID=$(stat -c %g "$key")|" \
        -e "s|^GRAFANA_ADMIN_PASSWORD=.*|GRAFANA_ADMIN_PASSWORD=$pw|" \
        "$DIR/.env.example" > "$ENV_FILE"
    echo "Created $ENV_FILE (mode 600). Grafana user: admin, password in that file."
fi

[ "${1:-}" = "--no-start" ] && exit 0

# Value of KEY as docker compose will see it: the shell environment wins over
# the .env file (last assignment, surrounding quotes removed).
env_get() {
    if [ -n "${!1:-}" ]; then printf '%s' "${!1}"; return; fi
    sed -n "s/^[[:space:]]*$1=//p" "$ENV_FILE" | tail -n 1 |
        sed -e 's/[[:space:]]*$//' -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/"
}

# Movie metadata for the exporter's licence-cost / genre metrics. A missing
# file would make Docker create a directory in its place, so fall back to an
# empty file (every play is then reported as unpriced) and say so.
movies="$(env_get MOVIES_JSONL)"
movies="${movies:-/path/to/data/raw/movies.jsonl}"
if [ ! -f "$movies" ]; then
    echo "WARNING: movies file $movies not found (set MOVIES_JSONL in monitoring/.env):" >&2
    echo "         the cost metrics will report every play as unpriced." >&2
    : > "$DIR/.movies_empty.jsonl"
    movies="$DIR/.movies_empty.jsonl"
fi
export MOVIES_JSONL="$movies"

slack="$(env_get SLACK_WEBHOOK_URL)"
email="$(env_get ALERT_EMAIL_TO)"
smtp="$(env_get SMTP_SMARTHOST)"
heartbeat="$(env_get HEARTBEAT_URL)"
if [ -n "$slack" ] && [[ "$slack" != https://hooks.slack.com/* ]]; then
    echo "WARNING: SLACK_WEBHOOK_URL does not look like https://hooks.slack.com/... ; check it." >&2
fi
if [ -z "$slack" ] && { [ -z "$email" ] || [ -z "$smtp" ]; }; then
    cat >&2 <<'MSG'

################################################################################
##  NO ALERT RECEIVER CONFIGURED: critical alerts (service down, success rate
##  below 95%, model degraded) would only show up in the Alertmanager /
##  Prometheus / Grafana UIs and REACH NOBODY.
##
##  Set SLACK_WEBHOOK_URL (or ALERT_EMAIL_TO + SMTP_*) in monitoring/.env,
##  rerun this script, then: bash monitoring/send_test_alert.sh
##
##  To (re)start anyway, e.g. restarting the live stack before the webhook
##  exists:  ALLOW_NO_NOTIFICATIONS=1 bash monitoring/setup.sh
################################################################################

MSG
    if [ "$(env_get ALLOW_NO_NOTIFICATIONS)" != "1" ]; then
        echo "Refusing to start without a notifying receiver (ALLOW_NO_NOTIFICATIONS is not 1)." >&2
        exit 2
    fi
    echo "ALLOW_NO_NOTIFICATIONS=1: starting with UI-only alerts." >&2
fi
if [ -z "$heartbeat" ]; then
    echo "WARNING: HEARTBEAT_URL is empty: nobody notices if Prometheus/Alertmanager itself dies." >&2
fi

bash "$DIR/test_rules.sh"

# Hash of every file under the given paths (names and contents). Compose
# gets it as a container label (see docker-compose.yml, "Config changes"), so
# `up -d` recreates a service when, and only when, its config changed. Plain
# `up -d` does not: git replaces a bind-mounted single file with a new inode,
# and a running container keeps the old one (ProfileAPIRateLimited was not
# loaded until a manual --force-recreate). Chosen over always force-recreating
# so that unrelated runs leave Prometheus/Alertmanager alone (no scrape gap,
# no restart of the alert pipeline, no re-sent notifications).
config_hash() {
    (cd "$DIR" && find "$@" -type f 2>/dev/null | LC_ALL=C sort | xargs sha256sum 2>/dev/null | sha256sum | cut -c1-16)
}
export CONFIG_HASH_PROMETHEUS="$(config_hash prometheus/prometheus.yml prometheus/alerts.yml)"
export CONFIG_HASH_ALERTMANAGER="$(config_hash alertmanager)"
export CONFIG_HASH_BLACKBOX="$(config_hash blackbox/blackbox.yml)"
export CONFIG_HASH_GRAFANA="$(config_hash grafana/provisioning grafana/dashboards)"

docker compose -f "$DIR/docker-compose.yml" --env-file "$ENV_FILE" up -d --build
docker compose -f "$DIR/docker-compose.yml" --env-file "$ENV_FILE" ps

# Readiness, and the rules Prometheus actually loaded.
PROMETHEUS_URL="${PROMETHEUS_URL:-http://127.0.0.1:9090}"
ALERTMANAGER_URL="${ALERTMANAGER_URL:-http://127.0.0.1:9093}"
READY_TIMEOUT="${READY_TIMEOUT:-90}"
wait_ready() {  # name url
    local deadline=$((SECONDS + READY_TIMEOUT))
    until curl -fsS -m 3 -o /dev/null "$2/-/ready" 2>/dev/null; do
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "ERROR: $1 not ready at $2/-/ready after ${READY_TIMEOUT}s (docker logs team24-mon-$1)" >&2
            return 1
        fi
        sleep 1
    done
    echo "$1 ready"
}
wait_ready prometheus "$PROMETHEUS_URL"
wait_ready alertmanager "$ALERTMANAGER_URL"
rules="$(curl -fsS -m 10 "$PROMETHEUS_URL/api/v1/rules" | python3 -c '
import json, sys
groups = json.load(sys.stdin)["data"]["groups"]
print(sum(len(g["rules"]) for g in groups), len(groups))
')" || { echo "ERROR: could not read $PROMETHEUS_URL/api/v1/rules" >&2; exit 1; }
echo "Prometheus has ${rules% *} rules loaded in ${rules#* } groups ($(grep -c '^ *- alert:' "$DIR/prometheus/alerts.yml") alert rules in alerts.yml)."
