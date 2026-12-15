#!/usr/bin/env python3
"""
Ingest ratings and watch events from our Kafka topic into raw CSV files.

Thin wrapper around pipeline/ingest.py (`python -m pipeline ingest`). The
broker and topic come from KAFKA_BOOTSTRAP / KAFKA_TOPIC (pipeline/config.py).

Usage:
    python3 scripts/ingest_kafka.py                      # default: 5M messages
    python3 scripts/ingest_kafka.py --num-messages 1000000
    python3 scripts/ingest_kafka.py --test                # quick test: 1000 messages

Prerequisites:
    SSH tunnel must be running: bash scripts/ssh_tunnel.sh
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.ingest import main  # noqa: E402

if __name__ == "__main__":
    main()
