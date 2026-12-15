#!/bin/bash
# Start SSH tunnel for Kafka access.
# Run in a separate terminal and leave running.
# Usage: bash scripts/ssh_tunnel.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEY_FILE="$SCRIPT_DIR/../mlip-tunnel-key"

if [ ! -f "$KEY_FILE" ]; then
    echo "ERROR: SSH key not found at $KEY_FILE"
    exit 1
fi

chmod 600 "$KEY_FILE"
echo "Starting SSH tunnel to Kafka (port 9092)..."
echo "Leave this running. Press Ctrl+C to stop."
ssh -i "$KEY_FILE" -L 9092:localhost:9092 tunnel@128.2.220.241 -NT -o StrictHostKeyChecking=no
