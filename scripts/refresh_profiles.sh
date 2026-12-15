#!/usr/bin/env bash
#
# Refresh the cold-start profile database without a redeploy: find users the
# app served in the last 26 h that are not in <profiles dir>/profiles.sqlite,
# fetch them from the User API at a polite pace (stops on the first HTTP 429,
# after 3000 requests or 45 min), rebuild the SQLite beside the old one and
# rename it into place. The running app re-checks the file every 60 s.
# Then (default on, PROFILES_SWEEP=0 or --no-sweep to skip) a resumable sweep
# of all ids 1..~760k, 2500 requests / 30 min of its own (pipeline/profile_sweep.py).
# Details: pipeline/profiles_refresh.py. Run it off-peak (graders are quietest
# 09:00-12:00 UTC); deploy/install_profile_refresh.sh puts it in cron.
#
#     bash scripts/refresh_profiles.sh                        # daily run
#     bash scripts/refresh_profiles.sh --dry-run              # count what is missing, write nothing
#     bash scripts/refresh_profiles.sh --max-requests 20      # small test run
#
# First run, empty directory (users.jsonl is copied, never modified):
#     bash scripts/refresh_profiles.sh --bootstrap-from "$TEAM24_DATA_DIR/raw/users.jsonl" --container ""
#
# Environment:
#     TEAM24_PROFILES_DIR  profiles directory (default $TEAM24_DATA_DIR/profiles)
#     TEAM24_DATA_DIR      default $HOME/team24-data
#     TEAM24_API_URL       course User API (pipeline/config.py default)
#     PROFILES_CONTAINER   app container whose logs list served users
#                          (default team24-rec-8082)
#     PROFILES_SWEEP       0 turns the id sweep off; SWEEP_MAX_ID, SWEEP_MAX_REQUESTS tune it
#     PYTHON               interpreter (default python3)
# Other options go to `python -m pipeline profiles-refresh` (--help). Exit
# status: 0 ok (also when stopped early by 429/budget/runtime), 1 failed (the
# live profiles.sqlite is untouched), 3 another run holds the lock.
#
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

DATA="${TEAM24_DATA_DIR:-$HOME/team24-data}"
export TEAM24_DATA_DIR="$DATA"
DIR="${TEAM24_PROFILES_DIR:-$DATA/profiles}"
ARGS=(--dir "$DIR" --container "${PROFILES_CONTAINER:-team24-rec-8082}")
[[ -f "$DATA/raw/users.jsonl" ]] && ARGS+=(--bootstrap-from "$DATA/raw/users.jsonl")
# Later options win in argparse, so the caller's --container/--bootstrap-from override.
exec nice -n 10 "${PYTHON:-python3}" -m pipeline profiles-refresh "${ARGS[@]}" "$@"
