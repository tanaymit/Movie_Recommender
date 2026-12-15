#!/usr/bin/env python3
"""
Create the time-based train/test split from raw ratings and watches.

Thin wrapper around pipeline/split.py, kept because the README and docs
reference this path. Same as `python -m pipeline split`.

- One cutoff (80th percentile of rating times) for ratings AND watches.
- Train = everything strictly before the cutoff; watches aggregated after
  the time filter.
- Test = ratings at/after the cutoff. Which already-seen pairs leave test is
  selected with --test-rule (an open team decision, see docs/m2/pipeline.md):
  m1 (default, M1 behaviour) or unseen (train independent of test).
- Fails if any test pair appears in train ratings or train watches.

Usage:
    PYTHONPATH=. python3 scripts/split_data.py [--test-ratio 0.2] [--since DATE] [--test-rule m1|unseen]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.split import main  # noqa: E402

if __name__ == "__main__":
    main()
