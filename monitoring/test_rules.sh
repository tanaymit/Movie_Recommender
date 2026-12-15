#!/bin/bash
# Check the Prometheus config (syntax) and run the alert-rule unit tests with promtool
# from the same pinned Prometheus image the stack runs.
#   bash monitoring/test_rules.sh
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${PROMETHEUS_IMAGE:-prom/prometheus:v3.5.0}"
run() { docker run --rm --entrypoint promtool -v "$DIR/prometheus:/rules:ro" -w /rules "$IMAGE" "$@"; }
docker run --rm --entrypoint promtool -v "$DIR/prometheus:/etc/prometheus:ro" "$IMAGE" \
    check config --syntax-only /etc/prometheus/prometheus.yml
run check rules alerts.yml
run test rules alerts_test.yml
echo "promtool: rules OK"
