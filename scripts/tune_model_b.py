#!/usr/bin/env python3
"""
Choose Model B's popularity-blend weight on a validation split.

The weight is selected on a split carved out of the TRAINING window only --
train on its first 80%, score on its last 20% -- so the test set is never
touched. Selecting it on test would be overfitting on test data, which the
offline evaluation plan explicitly commits to avoiding.

Thin wrapper around pipeline/tune.py (`python -m pipeline tune --model b`).
Writes evaluation/results/tuning/b.json.

Usage:
    PYTHONPATH=. python3 scripts/tune_model_b.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.tune import main  # noqa: E402

if __name__ == "__main__":
    main(["--model", "b", *sys.argv[1:]])
