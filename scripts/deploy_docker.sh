#!/usr/bin/env bash
#
# Build the inference image, verify a NEW app container, and switch traffic
# to it with no gap: an nginx edge container owns the public port and the app
# runs blue/green behind it on one of two 127.0.0.1-only ports.
#
#     graders -> <bind>:<port>  team24-edge-<port>  (nginx, deploy/nginx/)
#                    -> 127.0.0.1:<1xxxx>  <name>   (the live app)
#
#   1. build team24/recommender:<git sha> (":<sha>-dirty" with local changes)
#   2. start "<name>-next" on the idle app port (10000+port or 10001+port;
#      18082/18083 for 8082) with the model directory mounted read-only, and
#      run deploy/verify_service.py on it: /health reports the expected model
#      and version, loaded after this deploy, cold start with live User API
#      lookups; two known users get different lists; an unknown user gets 20
#      items; invalid IDs get a well-formed 200; p95 under 600 ms
#   3. render the edge config for the new port, with the popular-list
#      fallback taken from the new app (deploy/edge_config.py), test it with
#      `nginx -t`, put it live and reload nginx (graceful: in-flight requests
#      finish on the old workers), then check the edge serves the new app
#   4. stop the old app; rename "<name>-next" to "<name>"
#   Any failure before the old app is stopped rolls back (old config, nginx
#   reload, new app removed); the old app serves throughout.
#
# First run on the old layout (an app container publishing <port> itself):
# the edge container is created first, then the old app is stopped and the
# edge started in its place; that is the only gap (~0.3-0.5 s, printed). Use
# --dry-run to see what a run would do without changing anything.
#
# Usage (from the repo root):
#     bash scripts/deploy_docker.sh --model-dir "$TEAM24_DATA_DIR/models/serving/<version>" \
#         --port 8082 --bind 0.0.0.0
#     bash scripts/deploy_docker.sh --model-dir DIR --port 8082 --bind 0.0.0.0 --dry-run
#     bash scripts/deploy_docker.sh --model-dir DIR --port 8083 --bind 127.0.0.1 \
#         --users "80796 9" --latency 200 --verify-only
#
# The model directory must contain model_b_content.pkl and cold_start.pkl
# (the pipeline's serving bundle also has VERSION and metadata.json). Pass a
# version directory; a symlink such as `current` is resolved here so the
# container records which version it runs.
#
# Options:
#     --model-dir DIR    host directory mounted at /models (required)
#     --port PORT        public port (default 8083; production is 8082)
#     --bind ADDR        address to serve the public port on (default 127.0.0.1)
#     --name NAME        app container name (default team24-rec-<port>)
#     --tag TAG          image tag (default: git short SHA)
#     --users "A B"      known user IDs for the personalization check
#     --train-data PKL   pick known users from this train_data.pkl instead
#     --latency N        requests in the latency check (default 200, 0 = skip)
#     --no-build         reuse an existing image
#     --no-cold-start    do not require the cold-start model
#     --candidate-port P localhost port for the --verify-only / --no-edge candidate
#     --verify-only      verify a candidate and remove it; no switch (CI / tests)
#     --profiles-dir DIR mount DIR read-only at /profiles and set
#                        COLD_START_PROFILES_DB=/profiles/profiles.sqlite, a profile
#                        DB kept OUTSIDE the model bundle and replaced by
#                        scripts/refresh_profiles.sh; the app re-checks it every
#                        60 s, so new profiles need no redeploy. Default:
#                        $TEAM24_PROFILES_DIR if set, else the bundle's own DB.
#                        Both blue/green colours get the same mount. The file
#                        must exist at deploy time (else a warning, and the
#                        bundle DB is used); DIR and the file must be
#                        world-readable (uid 10001).
#     --request-log-dir DIR
#                        mount DIR read-WRITE at /request-log and set
#                        REQUEST_LOG_DIR, so the app appends one JSON row per
#                        request there (the experiment join key and M3's
#                        provenance record; see docs/m3/experimentation.md).
#                        Both blue/green colours get the same mount and write
#                        separate files. Keep it OUTSIDE the model bundle and
#                        in the team's shared location, not a personal home.
#                        DIR must exist and be other-writable (uid 10001).
#                        Default: $TEAM24_REQUEST_LOG_DIR if set, else no log.
#     --env K=V          extra container env var (repeatable), e.g. TEAM24_API_URL=...
#     --dry-run          print the current layout and the plan, change nothing
#     --edge-name NAME   edge container name (default team24-edge-<port>)
#     --edge-dir DIR     edge config directory (default
#                        ${TEAM24_EDGE_DIR:-~/.local/share/team24-edge}/<edge name>)
#     --app-ports "A B"  the two blue/green app ports on 127.0.0.1
#     --edge-image IMG   nginx image (default nginx:1.30.4-alpine)
#     --no-edge          old behaviour: the app publishes <bind>:<port> itself,
#                        swapped with a ~2.5 s gap (refused if an edge exists)
#
# Resource limits (env): APP_MEMORY=3g APP_CPUS=2 APP_PIDS=256 APP_TMPFS=64m
#     EDGE_MEMORY=128m EDGE_CPUS=1 EDGE_PIDS=64
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

IMAGE="${IMAGE:-team24/recommender}"
MODEL_DIR="" PORT=8083 BIND=127.0.0.1 NAME="" TAG="" USERS="" TRAIN_DATA=""
LATENCY=200 BUILD=1 COLD=1 VERIFY_ONLY=0 CAND_PORT="" DRY_RUN=0 EDGE=1
EDGE_NAME="" EDGE_DIR="" APP_PORTS="" EDGE_IMAGE="${EDGE_IMAGE:-nginx:1.30.4-alpine}"
APP_MEMORY="${APP_MEMORY:-3g}" APP_CPUS="${APP_CPUS:-2}" APP_PIDS="${APP_PIDS:-256}" APP_TMPFS="${APP_TMPFS:-64m}"
EDGE_MEMORY="${EDGE_MEMORY:-128m}" EDGE_CPUS="${EDGE_CPUS:-1}" EDGE_PIDS="${EDGE_PIDS:-64}"
EXTRA_ENV=() PROFILES_DIR="${TEAM24_PROFILES_DIR:-}"
REQUEST_LOG_DIR="${TEAM24_REQUEST_LOG_DIR:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir) MODEL_DIR="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --bind) BIND="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        --users) USERS="$2"; shift 2 ;;
        --train-data) TRAIN_DATA="$2"; shift 2 ;;
        --latency) LATENCY="$2"; shift 2 ;;
        --no-build) BUILD=0; shift ;;
        --no-cold-start) COLD=0; shift ;;
        --candidate-port) CAND_PORT="$2"; shift 2 ;;
        --verify-only|--stop-after) VERIFY_ONLY=1; shift ;;
        --profiles-dir) PROFILES_DIR="$2"; shift 2 ;;
        --request-log-dir) REQUEST_LOG_DIR="$2"; shift 2 ;;
        --env) EXTRA_ENV+=(-e "$2"); shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --edge-name) EDGE_NAME="$2"; shift 2 ;;
        --edge-dir) EDGE_DIR="$2"; shift 2 ;;
        --app-ports) APP_PORTS="$2"; shift 2 ;;
        --edge-image) EDGE_IMAGE="$2"; shift 2 ;;
        --no-edge) EDGE=0; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "ERROR: unknown option $1" >&2; exit 2 ;;
    esac
done

[[ -n "$MODEL_DIR" ]] || { echo "ERROR: --model-dir is required" >&2; exit 2; }
[[ -d "$MODEL_DIR" ]] || { echo "ERROR: model dir $MODEL_DIR does not exist" >&2; exit 1; }
MODEL_DIR="$(cd "$MODEL_DIR" && pwd -P)"   # resolve symlinks such as `current`
[[ -r "$MODEL_DIR/model_b_content.pkl" ]] \
    || { echo "ERROR: $MODEL_DIR/model_b_content.pkl not found or unreadable" >&2; exit 1; }
if [[ "$COLD" == "1" && ! -r "$MODEL_DIR/cold_start.pkl" ]]; then
    echo "ERROR: $MODEL_DIR/cold_start.pkl not found (use --no-cold-start to skip)" >&2; exit 1
fi
# The container runs as uid 10001: artifacts must be world-readable.
if find "$MODEL_DIR" -maxdepth 1 -type f ! -perm -o+r | grep -q .; then
    echo "ERROR: files in $MODEL_DIR are not world-readable (chmod o+r)" >&2; exit 1
fi
PROFILES_ARGS=()
if [[ -n "$PROFILES_DIR" ]]; then
    [[ -d "$PROFILES_DIR" ]] || { echo "ERROR: profiles dir $PROFILES_DIR does not exist" >&2; exit 1; }
    PROFILES_DIR="$(cd "$PROFILES_DIR" && pwd -P)"
    PROFILES_ARGS=(--mount "type=bind,source=$PROFILES_DIR,target=/profiles,readonly"
                   --label "team24.profiles_dir=$PROFILES_DIR")
    if [[ -r "$PROFILES_DIR/profiles.sqlite" ]]; then
        PROFILES_ARGS+=(-e COLD_START_PROFILES_DB=/profiles/profiles.sqlite)
        if [[ -n "$(find "$PROFILES_DIR/profiles.sqlite" ! -perm -o+r 2>/dev/null)" ]]; then
            echo "WARNING: $PROFILES_DIR/profiles.sqlite is not world-readable; the container (uid 10001) cannot open it" >&2
        fi
    else
        echo "WARNING: $PROFILES_DIR/profiles.sqlite does not exist yet; using the bundle's profile DB (run scripts/refresh_profiles.sh --bootstrap-from ..., then redeploy)" >&2
        PROFILES_DIR_NOFILE=1
    fi
fi
REQUEST_LOG_ARGS=()
if [[ -n "$REQUEST_LOG_DIR" ]]; then
    [[ -d "$REQUEST_LOG_DIR" ]] \
        || { echo "ERROR: request log dir $REQUEST_LOG_DIR does not exist (mkdir -p it first)" >&2; exit 1; }
    REQUEST_LOG_DIR="$(cd "$REQUEST_LOG_DIR" && pwd -P)"
    # Unlike /models and /profiles this mount is read-write, and the container
    # runs as uid 10001, which belongs to no group on the host: the directory
    # has to be other-writable. Checked here because the alternative is an app
    # that starts fine, disables its log, and silently collects nothing for a
    # week -- the failure this whole workstream exists to avoid.
    if find "$REQUEST_LOG_DIR" -maxdepth 0 ! -perm -o+w | grep -q .; then
        echo "ERROR: $REQUEST_LOG_DIR is not writable by the container (uid 10001)." >&2
        echo "       Fix: chmod 2777 $REQUEST_LOG_DIR" >&2
        exit 1
    fi
    REQUEST_LOG_ARGS=(--mount "type=bind,source=$REQUEST_LOG_DIR,target=/request-log"
                      -e REQUEST_LOG_DIR=/request-log
                      --label "team24.request_log_dir=$REQUEST_LOG_DIR")
fi
EXPECT_VERSION=""
[[ -f "$MODEL_DIR/VERSION" ]] && EXPECT_VERSION="$(head -n1 "$MODEL_DIR/VERSION" | cut -c1-64)"
if [[ -z "$TAG" ]]; then
    TAG="$(git rev-parse --short HEAD)"
    git diff --quiet HEAD -- . 2>/dev/null || TAG="$TAG-dirty"
fi
NAME="${NAME:-team24-rec-$PORT}"
CANDIDATE="$NAME-candidate"
PREVIOUS="$NAME-previous"
NEXT="$NAME-next"
EDGE_NAME="${EDGE_NAME:-team24-edge-$PORT}"
EDGE_DIR="${EDGE_DIR:-${TEAM24_EDGE_DIR:-$HOME/.local/share/team24-edge}/$EDGE_NAME}"
read -r PORT_A PORT_B <<< "${APP_PORTS:-$((10000 + PORT)) $((10001 + PORT))}"
[[ -n "${PORT_B:-}" && "$PORT_A" != "$PORT_B" ]] || { echo "ERROR: --app-ports needs two different ports" >&2; exit 2; }
for p in "$PORT_A" "$PORT_B"; do
    [[ "$p" != "$PORT" ]] || { echo "ERROR: app port $p is the public port" >&2; exit 2; }
done
# Where this host reaches the public port (healthchecks, confirmation).
LOCAL_ADDR="$([[ "$BIND" == 0.0.0.0 ]] && echo 127.0.0.1 || echo "$BIND")"

# One deploy per app/edge at a time; deploy/watchdog.sh skips a container
# whose lock is held. The lock directory must match the watchdog's
# (deploy/install_watchdog.sh sets XDG_RUNTIME_DIR in the cron line).
#
# flock is Linux-only. W1 runs this on a second machine that may be macOS,
# so fall back to an atomic mkdir lock there rather than failing outright.
LOCK_DIR="${XDG_RUNTIME_DIR:-/tmp}"
LOCK="$LOCK_DIR/team24-deploy-$NAME.lock"

take_lock() {  # lock-path fd label
    if command -v flock >/dev/null 2>&1; then
        eval "exec $2>\"$1\""
        flock -n "$2" || { echo "ERROR: another deploy of $3 is running ($1)" >&2; exit 1; }
        return
    fi
    local d="$1.d"
    if ! mkdir "$d" 2>/dev/null; then
        # A leftover directory from a killed run would block every later
        # deploy, so treat one with no live owner as stale.
        if [[ -f "$d/pid" ]] && ! kill -0 "$(cat "$d/pid")" 2>/dev/null; then
            echo "WARNING: clearing a stale deploy lock ($d)" >&2
            rm -rf "$d"
            mkdir "$d" 2>/dev/null || { echo "ERROR: another deploy of $3 is running ($d)" >&2; exit 1; }
        else
            echo "ERROR: another deploy of $3 is running ($d)" >&2; exit 1
        fi
    fi
    echo $$ > "$d/pid"
    MKDIR_LOCKS+=("$d")
}
MKDIR_LOCKS=()
cleanup_mkdir_locks() { for d in ${MKDIR_LOCKS[@]+"${MKDIR_LOCKS[@]}"}; do rm -rf "$d"; done; }
trap cleanup_mkdir_locks EXIT

if [[ "$DRY_RUN" == "0" ]]; then
    take_lock "$LOCK" 9 "$NAME"
    if [[ "$EDGE" == "1" && "$VERIFY_ONLY" == "0" ]]; then
        take_lock "$LOCK_DIR/team24-deploy-$EDGE_NAME.lock" 8 "$EDGE_NAME"
    fi
fi

# This shell may not have picked up the docker group yet; fall back to sg.
# docker_sh runs a shell snippet with Docker access in one go (each sg call
# costs ~100 ms, which matters inside the migration gap).
if command docker info >/dev/null 2>&1; then
    docker() { command docker "$@"; }
    docker_sh() { bash -c "$1"; }
elif sg docker -c "docker info" >/dev/null 2>&1; then
    docker() { sg docker -c "$(printf '%q ' docker "$@")"; }
    docker_sh() { sg docker -c "bash -c $(printf '%q' "$1")"; }
else
    echo "ERROR: cannot reach the Docker daemon" >&2; exit 1
fi
exists() { docker ps -a --format '{{.Names}}' | grep -qx "$1"; }
running() { [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" == "true" ]]; }
port_in_use() { ss -ltnH "sport = :$1" 2>/dev/null | grep -q .; }
# "ip:port" for every host port a container publishes.
published() { docker inspect -f '{{range $p, $c := .HostConfig.PortBindings}}{{range $c}}{{.HostIp}}:{{.HostPort}} {{end}}{{end}}' "$1" 2>/dev/null; }
# Milliseconds since the epoch. BSD date (macOS) has no %N and returns a
# literal "N", which broke the swap-gap arithmetic; W1 runs this on a second
# machine that may be a Mac.
now_ms() {
    local t
    t="$(date +%s%3N 2>/dev/null)"
    case "$t" in
        *[!0-9]*|"") echo $(( $(date +%s) * 1000 )) ;;
        *) echo "$t" ;;
    esac
}

oom_report() {  # name: say so plainly if the container ran out of memory
    local id oom kills="" ev
    id="$(docker inspect -f '{{.Id}}' "$1" 2>/dev/null)" || return 0
    oom="$(docker inspect -f '{{.State.OOMKilled}}' "$1" 2>/dev/null || echo false)"
    ev="/sys/fs/cgroup/system.slice/docker-$id.scope/memory.events"
    [[ -r "$ev" ]] && kills="$(awk '$1 == "oom_kill" {print $2}' "$ev")"
    if [[ "$oom" == "true" || "${kills:-0}" -gt 0 ]]; then
        echo "==> $1 ran OUT OF MEMORY (APP_MEMORY=$APP_MEMORY, oom_kill=${kills:-?}):" \
             "the model needs more memory than the limit; rerun with a larger APP_MEMORY" >&2
    fi
}

run_container() {  # name bind port [extra docker args...]
    local name="$1" bind="$2" port="$3"; shift 3
    # ${arr[@]+"${arr[@]}"} rather than "${arr[@]}": macOS ships bash 3.2,
    # where an empty array counts as unset under `set -u`. W1 runs this on a
    # second machine that may be a Mac.
    local cold_env=()
    [[ "$COLD" == "1" ]] || cold_env=(-e COLD_START_MODEL_PATH= -e COLD_START_REQUIRED=0)
    # Memory: the model grows with the training window. 1g held the ~24 h window
    # (~400 MB after bursts, 2 workers x 16 threads, model pages shared after the
    # preload fork) but not the real 7-day window (M4 O2): the 2026-11-27 bundle
    # (1.1 GB pickle) used 1.27 GiB after load and 1.73 GiB after 6,000 requests,
    # so the 11-26/27 deploys died while loading ("/health not ready after 90s";
    # 11-25 served fallback lists, likely the same limit). 3g leaves ~1.7x
    # headroom; oom_report names the cause next time.
    docker run -d --name "$name" \
        --restart unless-stopped \
        --read-only --tmpfs "/tmp:rw,noexec,nosuid,size=$APP_TMPFS" \
        --memory "$APP_MEMORY" --memory-swap "$APP_MEMORY" --cpus "$APP_CPUS" --pids-limit "$APP_PIDS" \
        -p "$bind:$port:8082" \
        --mount "type=bind,source=$MODEL_DIR,target=/models,readonly" \
        --label team24.role=app \
        --label "team24.model_dir=$MODEL_DIR" --label "team24.model_version=$EXPECT_VERSION" \
        --log-opt max-size=50m --log-opt max-file=10 \
        ${PROFILES_ARGS[@]+"${PROFILES_ARGS[@]}"} \
        ${REQUEST_LOG_ARGS[@]+"${REQUEST_LOG_ARGS[@]}"} \
        "$@" ${cold_env[@]+"${cold_env[@]}"} ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
        "$IMAGE:$TAG" >/dev/null
}

verify() {  # url since extra-args...
    local url="$1" since="$2"; shift 2
    local args=(--url "$url" --wait 90 --expect-model "Model B" --since "$since")
    [[ -n "$EXPECT_VERSION" ]] && args+=(--expect-version "$EXPECT_VERSION")
    [[ "$COLD" == "1" ]] && args+=(--require-cold-start)
    python3 deploy/verify_service.py "${args[@]}" "$@"
}

if [[ -n "$USERS" ]]; then
    read -r -a U <<< "$USERS"
    USER_CHECK=(--users "${U[@]}")
else
    USER_CHECK=(--train-data "${TRAIN_DATA:-${TEAM24_DATA_DIR:-$REPO/data}/processed/train_data.pkl}")
fi
CHECK=(--latency-requests "$LATENCY" "${USER_CHECK[@]}")
mkdir -p logs
RESULT="logs/deploy_docker_${NAME}_$(date -u +%Y%m%dT%H%M%SZ).json"

# ---------------------------------------------------------------------------
# Layout detection: what serves <port> now?
# ---------------------------------------------------------------------------
LAYOUT=fresh OLD_PORT=""
EDGE_EXISTS=0; EDGE_RUNNING=0
if [[ "$EDGE" == "1" && "$VERIFY_ONLY" == "0" ]]; then
    exists "$EDGE_NAME" && EDGE_EXISTS=1
    running "$EDGE_NAME" && EDGE_RUNNING=1
fi
if exists "$NAME"; then
    for b in $(published "$NAME"); do
        case "$b" in
            *:"$PORT") LAYOUT=direct ;;
            127.0.0.1:"$PORT_A"|127.0.0.1:"$PORT_B") LAYOUT=edge; OLD_PORT="${b##*:}" ;;
        esac
    done
    if [[ "$LAYOUT" == fresh ]]; then
        echo "ERROR: $NAME exists but publishes neither :$PORT nor 127.0.0.1:$PORT_A/$PORT_B ($(published "$NAME"))" >&2
        exit 1
    fi
fi
NEW_PORT="$PORT_A"
[[ "$OLD_PORT" == "$PORT_A" ]] && NEW_PORT="$PORT_B"

if [[ "$VERIFY_ONLY" == "0" ]]; then
    if [[ "$EDGE" == "0" ]]; then
        if [[ "$EDGE_EXISTS" == "1" ]] || exists "team24-edge-$PORT"; then
            echo "ERROR: an edge container serves :$PORT; --no-edge would fight it. Remove it first." >&2
            exit 1
        fi
        # Never take over a port that something other than our container holds.
        if [[ "$LAYOUT" != direct ]] && port_in_use "$PORT"; then
            echo "ERROR: port $PORT is already in use by another process" >&2; exit 1
        fi
    else
        if [[ "$EDGE_RUNNING" == "0" && "$LAYOUT" != direct ]] && port_in_use "$PORT"; then
            echo "ERROR: port $PORT is already in use by another process" >&2; exit 1
        fi
        if port_in_use "$NEW_PORT"; then
            echo "ERROR: app port $NEW_PORT is in use (not by $NAME); pick others with --app-ports" >&2; exit 1
        fi
    fi
fi

echo "==> Image:     $IMAGE:$TAG"
echo "==> Models:    $MODEL_DIR (version ${EXPECT_VERSION:-unversioned}, read-only at /models)"
if [[ -n "$PROFILES_DIR" ]]; then
    echo "==> Profiles:  $PROFILES_DIR (read-only at /profiles; $([[ -z "${PROFILES_DIR_NOFILE:-}" ]] && echo "COLD_START_PROFILES_DB=/profiles/profiles.sqlite" || echo "no profiles.sqlite yet: bundle DB"))"
fi
if [[ -n "$REQUEST_LOG_DIR" ]]; then
    echo "==> Request log: $REQUEST_LOG_DIR (read-write at /request-log; REQUEST_LOG_DIR=/request-log)"
fi
if [[ "$VERIFY_ONLY" == "1" ]]; then
    echo "==> Plan:      verify a candidate on 127.0.0.1:${CAND_PORT:-<free port>} and remove it (--verify-only)"
elif [[ "$EDGE" == "0" ]]; then
    echo "==> Container: $NAME on $BIND:$PORT (--no-edge: stop old, start new; short gap)"
else
    echo "==> Layout:    $LAYOUT$([[ -n "$OLD_PORT" ]] && echo " ($NAME on 127.0.0.1:$OLD_PORT)")," \
         "edge $EDGE_NAME $([[ "$EDGE_RUNNING" == 1 ]] && echo running || { [[ "$EDGE_EXISTS" == 1 ]] && echo stopped || echo absent; })"
    echo "==> Plan:"
    echo "    1. start $NEXT on 127.0.0.1:$NEW_PORT and verify it (old app keeps serving)"
    echo "    2. render $EDGE_DIR for $BIND:$PORT -> 127.0.0.1:$NEW_PORT, popular list from the new app; nginx -t"
    case "$LAYOUT/$EDGE_RUNNING" in
        edge/1)
            echo "    3. reload $EDGE_NAME (no gap), confirm through $LOCAL_ADDR:$PORT"
            echo "    4. stop and remove the old $NAME (127.0.0.1:$OLD_PORT); rename $NEXT -> $NAME" ;;
        direct/*)
            echo "    3. MIGRATION: create $EDGE_NAME ($EDGE_IMAGE, host network, $BIND:$PORT),"
            echo "       stop $NAME (it publishes :$PORT itself), start the edge in its place -- the only gap, ~0.4 s"
            echo "    4. confirm through $LOCAL_ADDR:$PORT; remove the old $NAME; rename $NEXT -> $NAME"
            echo "       (on failure: remove the edge and restart the old $NAME)" ;;
        *)
            echo "    3. (re)create and start $EDGE_NAME on $BIND:$PORT, confirm through it"
            echo "    4. rename $NEXT -> $NAME" ;;
    esac
fi
if [[ "$DRY_RUN" == "1" ]]; then
    echo "==> Dry run: nothing changed."
    exit 0
fi

# 1. Build.
if [[ "$BUILD" == "1" ]]; then
    echo "==> Building $IMAGE:$TAG ..."
    docker build -q -t "$IMAGE:$TAG" . >/dev/null
fi

# ---------------------------------------------------------------------------
# --verify-only and --no-edge: the original candidate flow.
# ---------------------------------------------------------------------------
if [[ "$VERIFY_ONLY" == "1" || "$EDGE" == "0" ]]; then
    CAND_PORT="${CAND_PORT:-$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')}"
    docker rm -f "$CANDIDATE" >/dev/null 2>&1 || true
    STARTED="$(date -u +%Y-%m-%dT%H:%M:%S+00:00)"
    run_container "$CANDIDATE" 127.0.0.1 "$CAND_PORT"
    echo "==> Candidate $CANDIDATE on 127.0.0.1:$CAND_PORT; verifying ..."
    if ! verify "http://127.0.0.1:$CAND_PORT" "$STARTED" "${CHECK[@]}" --json-out "$RESULT"; then
        echo "==> Candidate failed; $NAME was not touched. Candidate logs:" >&2
        oom_report "$CANDIDATE"
        docker logs --tail 30 "$CANDIDATE" >&2 || true
        docker rm -f "$CANDIDATE" >/dev/null 2>&1 || true
        exit 1
    fi
    docker rm -f "$CANDIDATE" >/dev/null
    echo "    candidate verified: $RESULT"
    if [[ "$VERIFY_ONLY" == "1" ]]; then
        echo "==> Verified $IMAGE:$TAG with $MODEL_DIR (no swap: --verify-only)."
        exit 0
    fi

    # Swap: stop the old container (kept for rollback), start the new one.
    docker rm -f "$PREVIOUS" >/dev/null 2>&1 || true
    HAD_OLD=0
    if exists "$NAME"; then
        HAD_OLD=1
        docker rename "$NAME" "$PREVIOUS"
        docker update --restart no "$PREVIOUS" >/dev/null
    fi
    SWAP_START="$(date -u +%Y-%m-%dT%H:%M:%S+00:00)"
    T0="$(now_ms)"
    [[ "$HAD_OLD" == "1" ]] && docker stop -t 20 "$PREVIOUS" >/dev/null
    if run_container "$NAME" "$BIND" "$PORT" \
            && verify "http://$LOCAL_ADDR:$PORT" "$SWAP_START" --health-only; then
        T1="$(now_ms)"
        [[ "$HAD_OLD" == "1" ]] && docker rm "$PREVIOUS" >/dev/null
        echo "    swap: old stopped -> new healthy in $((T1 - T0)) ms"
        echo "==> Deployed $IMAGE:$TAG as $NAME on $BIND:$PORT."
        exit 0
    fi

    echo "==> New $NAME failed after the swap; rolling back." >&2
    oom_report "$NAME"
    docker logs --tail 30 "$NAME" >&2 || true
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    if [[ "$HAD_OLD" == "1" ]]; then
        docker rename "$PREVIOUS" "$NAME"
        docker update --restart unless-stopped "$NAME" >/dev/null
        docker start "$NAME" >/dev/null && echo "==> Restarted the previous $NAME." >&2
    fi
    exit 1
fi

# ---------------------------------------------------------------------------
# Edge mode: blue/green behind nginx.
# ---------------------------------------------------------------------------
CONF="$EDGE_DIR/conf"
STAGING="$CONF/.staging"
mkdir -p "$CONF"

edge_test() {  # nginx -t on the staged config, in the edge or a throwaway container
    if [[ "$EDGE_RUNNING" == "1" ]]; then
        docker exec "$EDGE_NAME" nginx -q -t -c /etc/team24-edge/.staging/nginx.conf
    else
        docker run --rm --network none --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp \
            -v "$CONF:/etc/team24-edge:ro" --entrypoint nginx "$EDGE_IMAGE" \
            -q -t -c /etc/team24-edge/.staging/nginx.conf
    fi
}

create_edge() {
    docker rm -f "$EDGE_NAME" >/dev/null 2>&1 || true
    # --network host: nginx owns <bind>:<port> itself (no docker-proxy in the
    # path, real client addresses for the /metrics allow-list) and reaches
    # the app on 127.0.0.1. Read-only, unprivileged, temp files on tmpfs.
    # --restart no until it is up: while the old app still holds the port,
    # nginx exits on bind() and Docker's restart backoff (0.1, 0.2, 0.4 s...)
    # would stretch the gap; edge_up retries every 50 ms instead. Once it
    # serves, the policy is raised to `always` (docker update, below).
    docker create --name "$EDGE_NAME" \
        --restart no \
        --network host \
        --user "$(id -u):$(id -g)" \
        --read-only --tmpfs "/tmp:rw,noexec,nosuid,size=32m" \
        --memory "$EDGE_MEMORY" --memory-swap "$EDGE_MEMORY" --cpus "$EDGE_CPUS" --pids-limit "$EDGE_PIDS" \
        --ulimit nofile=65536:65536 \
        -v "$CONF:/etc/team24-edge:ro" \
        --label team24.role=edge --label "team24.edge_dir=$EDGE_DIR" --label "team24.app=$NAME" \
        --health-cmd "wget -q -O /dev/null http://$LOCAL_ADDR:$PORT/edge-health || exit 1" \
        --health-interval 10s --health-timeout 2s --health-retries 3 --health-start-period 5s \
        --log-opt max-size=20m --log-opt max-file=5 \
        --entrypoint nginx "$EDGE_IMAGE" -c /etc/team24-edge/nginx.conf -g "daemon off;" >/dev/null
}

edge_up() {  # start the edge until it answers (retrying while the old listener lets go of the port)
    local deadline=$(( $(now_ms) + ${1:-20000} ))
    while (( $(now_ms) < deadline )); do
        running "$EDGE_NAME" || docker start "$EDGE_NAME" >/dev/null 2>&1 || true
        if curl -fs -m 0.5 -o /dev/null "http://$LOCAL_ADDR:$PORT/edge-health"; then
            return 0
        fi
        sleep 0.05
    done
    return 1
}

# Reload nginx in place. Never `docker kill -s HUP`: any `docker kill`, even
# with a non-terminating signal, sets HasBeenManuallyStopped on the container,
# and dockerd then skips it on daemon start under `unless-stopped` (the edge
# stayed down after a VM reboot until the watchdog started it).
# -c is needed: bare `nginx -s reload` reads /etc/nginx/nginx.conf for the pid file.
reload_edge() {
    docker exec "$EDGE_NAME" nginx -c /etc/team24-edge/nginx.conf -s reload >/dev/null
}

# The edge uses `always` so a reboot always brings it back, even if something
# marked it manually stopped. The apps stay `unless-stopped` on purpose:
# blue/green stops the old colour, and `always` would resurrect it after a
# reboot with both colours running. Idempotent; no restart of the container.
ensure_edge_restart_policy() {
    local cur
    cur="$(docker inspect -f '{{.HostConfig.RestartPolicy.Name}}' "$EDGE_NAME" 2>/dev/null || true)"
    if [[ "$cur" != always ]]; then
        docker update --restart always "$EDGE_NAME" >/dev/null
        echo "    $EDGE_NAME restart policy: ${cur:-none} -> always"
    fi
}

confirm_edge() {  # the edge serves the NEW app (its /health is newer than this deploy)
    local i
    for i in $(seq 40); do
        verify "http://$LOCAL_ADDR:$PORT" "$STARTED" --wait 2 --health-only >/dev/null 2>&1 && break
        sleep 0.25
    done
    verify "http://$LOCAL_ADDR:$PORT" "$STARTED" --wait 5 --latency-requests 0 "${USER_CHECK[@]}"
}

retire_old() {  # the old app on OLD_PORT -> stopped and removed; NEXT becomes NAME
    if [[ "$LAYOUT" == edge ]] && exists "$NAME"; then
        docker rm -f "$PREVIOUS" >/dev/null 2>&1 || true
        docker rename "$NAME" "$PREVIOUS"
        docker update --restart no "$PREVIOUS" >/dev/null
        docker rename "$NEXT" "$NAME"
        # nginx's old workers finish their in-flight requests first;
        # gunicorn's graceful stop finishes any it still has.
        sleep 1
        docker stop -t 20 "$PREVIOUS" >/dev/null && docker rm "$PREVIOUS" >/dev/null
    else
        docker rename "$NEXT" "$NAME"
    fi
}

cleanup_next() {
    oom_report "$NEXT"
    docker logs --tail 30 "$NEXT" >&2 || true
    docker rm -f "$NEXT" >/dev/null 2>&1 || true
}

# 2. The new app on the idle port; the old one keeps serving.
docker rm -f "$NEXT" >/dev/null 2>&1 || true
STARTED="$(date -u +%Y-%m-%dT%H:%M:%S+00:00)"
run_container "$NEXT" 127.0.0.1 "$NEW_PORT" -e GUNICORN_KEEPALIVE=0
echo "==> $NEXT on 127.0.0.1:$NEW_PORT; verifying ..."
if ! verify "http://127.0.0.1:$NEW_PORT" "$STARTED" "${CHECK[@]}" --json-out "$RESULT"; then
    echo "==> New app failed verification; nothing else was touched. Its logs:" >&2
    cleanup_next; exit 1
fi
echo "    verified: $RESULT"

# 3. Edge config for the new port, tested before it goes live.
rm -rf "$STAGING"
if ! python3 deploy/edge_config.py render --out "$STAGING" --listen "$BIND:$PORT" \
        --app-port "$NEW_PORT" --popular-url "http://127.0.0.1:$NEW_PORT" >/dev/null \
        || ! edge_test; then
    echo "==> Edge config failed to render or test; nothing else was touched." >&2
    cleanup_next; exit 1
fi
echo "    edge config staged and tested (popular list from the new app)"

if [[ "$LAYOUT" == edge && "$EDGE_RUNNING" == "1" ]]; then
    python3 deploy/edge_config.py promote --dir "$CONF"
    ensure_edge_restart_policy
    T0="$(now_ms)"
    reload_edge
    if confirm_edge; then
        echo "    edge switched to 127.0.0.1:$NEW_PORT and confirmed in $(( $(now_ms) - T0 )) ms"
    else
        echo "==> The edge did not confirm the new app; rolling back the edge config." >&2
        python3 deploy/edge_config.py rollback --dir "$CONF" && reload_edge || true
        cleanup_next; exit 1
    fi
    # 4. Retire the old app.
    retire_old
else
    # First run (migration from the direct layout), a fresh host, or an edge
    # container that is missing or stopped: (re)create it.
    create_edge
    python3 deploy/edge_config.py promote --dir "$CONF"
    HAD_OLD=0
    if [[ "$LAYOUT" == direct ]]; then
        HAD_OLD=1
        docker rm -f "$PREVIOUS" >/dev/null 2>&1 || true
        docker rename "$NAME" "$PREVIOUS"
        docker update --restart no "$PREVIOUS" >/dev/null
        echo "==> Migrating: stopping $PREVIOUS (direct on :$PORT), starting $EDGE_NAME in its place ..."
    fi
    # The gap. SIGKILL rather than a graceful stop: gunicorn's graceful exit
    # takes ~0.8 s, during which the port refuses every request, while a
    # request in flight at the kill (~3 ms of work at ~8 req/s) is rare. One
    # docker_sh call kills the old app and starts the edge, retrying while
    # Docker releases the port.
    T0="$(now_ms)"
    docker_sh "$(printf 'old=%q edge=%q url=%q\n' "$([[ "$HAD_OLD" == 1 ]] && echo "$PREVIOUS")" "$EDGE_NAME" \
            "http://$LOCAL_ADDR:$PORT/edge-health")"'
        [ -n "$old" ] && docker kill "$old" >/dev/null 2>&1
        for i in $(seq 400); do
            [ "$(docker inspect -f "{{.State.Running}}" "$edge")" = true ] || docker start "$edge" >/dev/null 2>&1
            curl -fs -m 0.5 -o /dev/null "$url" && exit 0
            sleep 0.05
        done
        exit 1' || true
    if edge_up 10000; then
        echo "    port $PORT: old listener stopped -> edge answering in $(( $(now_ms) - T0 )) ms"
    fi
    if running "$EDGE_NAME" && confirm_edge; then
        docker update --restart always "$EDGE_NAME" >/dev/null
        [[ "$HAD_OLD" == "1" ]] && docker rm "$PREVIOUS" >/dev/null
        retire_old
    else
        echo "==> The edge did not come up serving the new app; rolling back." >&2
        docker logs --tail 20 "$EDGE_NAME" >&2 || true
        docker rm -f "$EDGE_NAME" >/dev/null 2>&1 || true
        if [[ "$HAD_OLD" == "1" ]]; then
            docker rename "$PREVIOUS" "$NAME"
            docker update --restart unless-stopped "$NAME" >/dev/null
            docker start "$NAME" >/dev/null && echo "==> Restarted the previous $NAME on :$PORT." >&2
        elif [[ "$LAYOUT" == edge ]] && python3 deploy/edge_config.py rollback --dir "$CONF"; then
            # The edge was down before this deploy; bring it back on the old app.
            create_edge && edge_up 10000 && echo "==> Restarted $EDGE_NAME on the old $NAME." >&2
        fi
        cleanup_next; exit 1
    fi
fi
rm -rf "$STAGING"
echo "==> Deployed $IMAGE:$TAG as $NAME on 127.0.0.1:$NEW_PORT behind $EDGE_NAME ($BIND:$PORT)."
