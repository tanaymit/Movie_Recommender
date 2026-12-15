#!/bin/sh
# Keep an SSH port forward 127.0.0.1:9092 -> broker localhost:9092 alive forever.
# The process never exits on its own, so containers sharing this network
# namespace (the kafka exporter) never lose their network.
set -u

KEY="${TUNNEL_KEY_PATH:-/run/secrets/kafka-tunnel-key}"
TARGET="${TUNNEL_TARGET:-tunnel@128.2.220.241}"
LOCAL="${TUNNEL_LOCAL:-127.0.0.1:9092}"
REMOTE="${TUNNEL_REMOTE:-localhost:9092}"
KNOWN_HOSTS="${HOME:-/home/tunnel}/.ssh/known_hosts"

mkdir -p "$(dirname "$KNOWN_HOSTS")"

# The broker advertises "localhost", which clients may resolve to ::1 first;
# forward on ::1 too when the namespace has it, so they don't log ECONNREFUSED.
EXTRA=""
LOCAL_PORT="${LOCAL##*:}"
if grep -q '^00000000000000000000000000000001 ' /proc/net/if_inet6 2>/dev/null; then
    EXTRA="-L [::1]:$LOCAL_PORT:$REMOTE"
fi
backoff=1
while true; do
    if [ ! -r "$KEY" ]; then
        echo "$(date -u +%FT%TZ) tunnel: key $KEY not readable; retrying in 30s" >&2
        sleep 30
        continue
    fi
    echo "$(date -u +%FT%TZ) tunnel: connecting $LOCAL -> $TARGET:$REMOTE"
    start=$(date +%s)
    ssh -i "$KEY" -NT \
        -L "$LOCAL:$REMOTE" $EXTRA \
        -o BatchMode=yes \
        -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
        -o ConnectTimeout=15 \
        -o StrictHostKeyChecking=accept-new \
        -o UserKnownHostsFile="$KNOWN_HOSTS" \
        "$TARGET"
    rc=$?
    # A connection that lived a while resets the backoff.
    if [ $(( $(date +%s) - start )) -gt 60 ]; then backoff=1; fi
    echo "$(date -u +%FT%TZ) tunnel: ssh exited rc=$rc; reconnecting in ${backoff}s" >&2
    sleep "$backoff"
    backoff=$(( backoff * 2 )); [ "$backoff" -gt 60 ] && backoff=60
done
