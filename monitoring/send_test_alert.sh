#!/bin/bash
# Push a test alert into Alertmanager and check that it was delivered.
#   bash monitoring/send_test_alert.sh                 # Alertmanager on 127.0.0.1:9093
#   AM_URL=http://127.0.0.1:39093 bash monitoring/send_test_alert.sh
# Waits up to READY_TIMEOUT seconds (default 30) for Alertmanager to be ready,
# so it can be run right after `docker compose up -d alertmanager`.
#
# The alert (TestAlert, severity warning) goes through the normal route, so it
# arrives wherever real alerts go: the Slack channel and/or the e-mail address
# in monitoring/.env, after group_wait (30 s). It resolves by itself after
# 5 minutes (a [RESOLVED] message follows). Exit 0 only if at least one
# Slack/e-mail notification was sent and none failed.
set -euo pipefail
AM="${AM_URL:-http://127.0.0.1:9093}"
WAIT="${WAIT_SECONDS:-50}"
READY_TIMEOUT="${READY_TIMEOUT:-30}"

# "integration sent failed" per integration, from Alertmanager's own counters.
counts() {
    curl -fsS "$AM/metrics" | awk '
        /^alertmanager_notifications_total\{/        { split($0, a, "integration=\""); split(a[2], b, "\""); s[b[1]] = $NF }
        /^alertmanager_notifications_failed_total\{/ { split($0, a, "integration=\""); split(a[2], b, "\""); f[b[1]] += $NF }
        END { for (k in s) print k, s[k], f[k] + 0 }' | sort
}

waited=0
until curl -fsS --max-time 2 "$AM/-/ready" >/dev/null 2>&1; do
    if [ "$waited" -ge "$READY_TIMEOUT" ]; then
        echo "Alertmanager not ready at $AM after ${READY_TIMEOUT}s; check: docker logs team24-mon-alertmanager" >&2
        exit 1
    fi
    [ "$waited" = 0 ] && echo "Waiting for Alertmanager at $AM (up to ${READY_TIMEOUT}s)..." >&2
    sleep 1
    waited=$((waited + 1))
done
before="$(counts)"
starts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
ends="$(date -u -d '+5 minutes' +%Y-%m-%dT%H:%M:%SZ)"
curl -fsS -X POST -H 'Content-Type: application/json' "$AM/api/v2/alerts" -d @- <<JSON
[{"labels": {"alertname": "TestAlert", "severity": "warning", "source": "send_test_alert.sh"},
  "annotations": {"summary": "Test alert from $(hostname) at $starts (safe to ignore)",
                  "description": "Sent by monitoring/send_test_alert.sh to check alert delivery. Resolves in 5 minutes."},
  "startsAt": "$starts", "endsAt": "$ends"}]
JSON
echo "Test alert sent to $AM; waiting ${WAIT}s for the notification (group_wait is 30s)..."
sleep "$WAIT"
after="$(counts)"

ok=0; bad=0
while read -r name sent failed; do
    read -r _ sent0 failed0 <<<"$(grep "^$name " <<<"$before" || echo "$name 0 0")"
    ds=$(awk -v a="$sent" -v b="$sent0" 'BEGIN{print a-b}')
    df=$(awk -v a="$failed" -v b="$failed0" 'BEGIN{print a-b}')
    [ "$ds" = 0 ] && [ "$df" = 0 ] && continue
    note=""; [ "$name" = webhook ] && note=" (includes the Watchdog heartbeat, if HEARTBEAT_URL is set)"
    echo "  $name: $ds sent, $df failed$note"
    case "$name" in slack|email) [ "$df" = 0 ] && ok=1 || bad=1 ;; esac
done <<<"$after"

if [ "$bad" = 1 ]; then
    echo "FAILED: a notification could not be delivered; see: docker logs team24-mon-alertmanager" >&2
    exit 1
fi
if [ "$ok" = 0 ]; then
    echo "NOTHING SENT: no Slack/e-mail receiver is configured (or it is still waiting)." >&2
    echo "Set SLACK_WEBHOOK_URL or ALERT_EMAIL_TO in monitoring/.env, then:" >&2
    echo "  docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env up -d alertmanager" >&2
    exit 1
fi
echo "OK: delivered. Check the Slack channel / inbox for '[FIRING] TestAlert'."
