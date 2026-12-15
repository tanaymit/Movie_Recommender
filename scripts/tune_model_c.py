#!/usr/bin/env python3
"""
Choose Model C's user_identity flag and popularity-blend weight on a
validation split.

Uses the same validation split as Model B: train on the first 80% of the
training window, score on its last 20%, with already-seen items removed from
the validation positives. The test set is never touched.

Thin wrapper around pipeline/tune.py (`python -m pipeline tune --model c`).
Writes evaluation/results/tuning/c.json.

Usage:
    PYTHONPATH=. python3 scripts/tune_model_c.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.tune import main  # noqa: E402

if __name__ == "__main__":
    main(["--model", "c", *sys.argv[1:]])
