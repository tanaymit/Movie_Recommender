#!/usr/bin/env bash
#
# Deploy the recommendation service on port 8082.
#
# Rebuilds the model artifact from the current split, restarts the tmux
# session, and verifies the endpoint actually returns PERSONALIZED results
# before declaring success.
#
# The verification step matters: if the model artifact is missing or stale,
# serving/app.py silently falls back to a hardcoded popular list and returns
# the SAME 20 movies to every user. That still answers HTTP 200, so it looks
# healthy while failing the milestone's requirement that at least 10% of
# responses be personalized.
#
# Usage (from the repo root, on the VM):
#     bash scripts/deploy_service.sh          # deploys Model B (default)
#     REC_MODEL=a bash scripts/deploy_service.sh
#     COLD_START=0 bash scripts/deploy_service.sh   # without the shared cold-start model
#     TEAM24_DATA_DIR=/opt/team24/data CHECK_USERS="80796 9 10" bash scripts/deploy_service.sh
#
# By default the shared cold-start recommender (models/cold_start.py) is built
# and enabled, so users unknown to the selected model -- including users who
# sign up after training -- are ranked from their signup self-description,
# fetched live from the User API.
#
# Configuration (env vars; same names as serving/config.py):
#     TEAM24_DATA_DIR   data root with raw/ processed/ models/   (default <repo>/data)
#     TEAM24_API_URL    course API, also used for live profiles  (default in serving/config.py)
#     MODEL_DIR         where artifacts are written and loaded   (default $TEAM24_DATA_DIR/models)
#     CHECK_USERS       known user IDs for the personalization check
#                       (default: the 3 most active users in train_data.pkl)
#
# Success is decided from the new process's /health (model, version,
# loaded_at, cold start), not from the append-only log.
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

REC_MODEL="${REC_MODEL:-b}"
PORT="${PORT:-8082}"
HOST="${HOST:-0.0.0.0}"
SESSION="${SESSION:-rec-service}"
PYTHON="${PYTHON:-python3}"
COLD_START="${COLD_START:-1}"
export TEAM24_DATA_DIR="${TEAM24_DATA_DIR:-$REPO/data}"
export MODEL_DIR="${MODEL_DIR:-$TEAM24_DATA_DIR/models}"
TRAIN_DATA="$TEAM24_DATA_DIR/processed/train_data.pkl"
MOVIES="$TEAM24_DATA_DIR/raw/movies.jsonl"
COLD_START_MODEL_PATH="${COLD_START_MODEL_PATH:-$MODEL_DIR/cold_start.pkl}"
COLD_START_USERS_PATH="${COLD_START_USERS_PATH:-$TEAM24_DATA_DIR/raw/users.jsonl}"
# Unset API URLs fall through to the defaults in serving/config.py.
API_DESC="${COLD_START_API_URL:-${TEAM24_API_URL:-default User API}}"
CHECK_USERS="${CHECK_USERS:-}"
mkdir -p "$MODEL_DIR"

echo "==> Repo:   $REPO"
echo "==> Data:   $TEAM24_DATA_DIR"
echo "==> Model:  $REC_MODEL -> $MODEL_DIR"
echo "==> Port:   $PORT"
echo "==> Cold start: $([[ "$COLD_START" == "1" ]] && echo "on ($API_DESC)" || echo off)"

# 1. Ensure the processed split exists.
if [[ ! -f "$TRAIN_DATA" ]]; then
    echo "==> No train_data.pkl; building split..."
    PYTHONPATH=. "$PYTHON" scripts/split_data.py
fi

# 2. Rebuild the artifact the service will load.
case "$REC_MODEL" in
    b)
        ARTIFACT="$MODEL_DIR/model_b_content.pkl"
        echo "==> Training Model B -> $ARTIFACT"
        TRAIN_DATA="$TRAIN_DATA" MOVIES="$MOVIES" ARTIFACT="$ARTIFACT" PYTHONPATH=. "$PYTHON" - <<'PY'
import os, pickle
from models.model_b.content_based import ContentBasedRecommender
with open(os.environ["TRAIN_DATA"], "rb") as f:
    train = pickle.load(f)
model = ContentBasedRecommender(movies_path=os.environ["MOVIES"])
model.train(train)
model.save(os.environ["ARTIFACT"])
print("saved", os.environ["ARTIFACT"])
PY
        ;;
    a)
        ARTIFACT="$MODEL_DIR/model_a_als.pkl"
        echo "==> Training Model A -> $ARTIFACT"
        TRAIN_DATA="$TRAIN_DATA" ARTIFACT="$ARTIFACT" PYTHONPATH=. "$PYTHON" - <<'PY'
import os, pickle
from models.model_a.collaborative_filtering import CollaborativeFilteringALS
with open(os.environ["TRAIN_DATA"], "rb") as f:
    train = pickle.load(f)
model = CollaborativeFilteringALS(factors=64, iterations=15, regularization=0.05)
model.train(train)
model.save(os.environ["ARTIFACT"])
print("saved", os.environ["ARTIFACT"])
PY
        ;;
    *)
        echo "ERROR: REC_MODEL must be 'a' or 'b' (got '$REC_MODEL')" >&2
        exit 1
        ;;
esac

[[ -f "$ARTIFACT" ]] || { echo "ERROR: $ARTIFACT was not created" >&2; exit 1; }

# 2b. Build the shared cold-start model from the same split.
# The app loads $MODEL_DIR/cold_start.pkl by default, so COLD_START=0 must
# disable it explicitly with an empty path.
COLD_ENV="COLD_START_MODEL_PATH=''"
VERIFY_COLD=()
if [[ "$COLD_START" == "1" ]]; then
    echo "==> Training cold-start model -> $COLD_START_MODEL_PATH"
    PYTHONPATH=. "$PYTHON" -m scripts.train_cold_start \
        --train "$TRAIN_DATA" \
        --movies "$MOVIES" \
        --settings evaluation/results/cold_start/selection.json \
        --output "$COLD_START_MODEL_PATH" >/dev/null
    [[ -f "$COLD_START_MODEL_PATH" ]] \
        || { echo "ERROR: $COLD_START_MODEL_PATH was not created" >&2; exit 1; }
    COLD_ENV="COLD_START_MODEL_PATH='$COLD_START_MODEL_PATH' COLD_START_USERS_PATH='$COLD_START_USERS_PATH'"
    [[ -n "${COLD_START_API_URL:-}" ]] && COLD_ENV="$COLD_ENV COLD_START_API_URL='$COLD_START_API_URL'"
    VERIFY_COLD=(--require-cold-start)
fi
API_ENV=""
[[ -n "${TEAM24_API_URL:-}" ]] && API_ENV="TEAM24_API_URL='$TEAM24_API_URL'"

# Version /health must report: what the server computes for this artifact.
EXPECT_VERSION="${MODEL_VERSION:-$(PYTHONPATH=. "$PYTHON" -c \
    'import os, sys; from serving.model_loader import artifact_version; print(artifact_version(sys.argv[1], os.environ["MODEL_DIR"]))' \
    "$ARTIFACT")}"

# 3. Restart the service.
mkdir -p logs
DEPLOY_START="$(date -u +%Y-%m-%dT%H:%M:%S+00:00)"
echo "==> Restarting tmux session '$SESSION' (deploy started $DEPLOY_START)..."
tmux kill-session -t "$SESSION" 2>/dev/null || true
sleep 2
echo "===== deploy $DEPLOY_START model=$REC_MODEL version=$EXPECT_VERSION =====" >> logs/serving.log
tmux new-session -d -s "$SESSION" \
    "cd '$REPO' && PYTHONPATH=. REC_MODEL=$REC_MODEL HOST=$HOST PORT=$PORT TEAM24_DATA_DIR='$TEAM24_DATA_DIR' MODEL_DIR='$MODEL_DIR' MODEL_VERSION='${MODEL_VERSION:-}' $API_ENV $COLD_ENV $PYTHON serving/app.py 2>&1 | tee -a logs/serving.log"

# 4-6. Verify the NEW process over HTTP: /health (model, version, loaded_at
# after this deploy, cold start with live lookups), output format,
# PERSONALIZATION (the check that catches a silent fallback to a fixed list),
# an unknown user and invalid IDs.
case "$REC_MODEL" in a) EXPECT_MODEL="Model A" ;; b) EXPECT_MODEL="Model B" ;; esac
if [[ -n "$CHECK_USERS" ]]; then
    read -r -a USERS_ARGS <<< "$CHECK_USERS"
    USERS_ARGS=(--users "${USERS_ARGS[@]}")
else
    USERS_ARGS=(--train-data "$TRAIN_DATA")
fi
echo "==> Verifying http://localhost:$PORT ..."
if ! "$PYTHON" deploy/verify_service.py --url "http://localhost:$PORT" --wait 60 \
        --expect-model "$EXPECT_MODEL" --expect-version "$EXPECT_VERSION" --since "$DEPLOY_START" \
        "${VERIFY_COLD[@]}" "${USERS_ARGS[@]}"; then
    echo "       Startup log of this deploy:" >&2
    sed -n "/===== deploy $DEPLOY_START/,\$p" logs/serving.log | grep -iE 'Serving with|Failed|not found|cold-start|Error' | tail -8 >&2
    exit 1
fi

echo
echo "==> Deployed. Serving on port $PORT:"
curl -s -m 5 "http://localhost:$PORT/health"
echo
