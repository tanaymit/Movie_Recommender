#!/bin/bash
# Create (or reset) a read-only Grafana Viewer account, e.g. for the team mentor.
#   bash monitoring/create_viewer.sh <login>                    # create; password printed ONCE
#   bash monitoring/create_viewer.sh <login> --reset-password   # new password for an existing user
#
# Idempotent: an existing user is only (re)set to the Viewer role; its password
# is left alone unless --reset-password is given. The generated password is
# printed once to the terminal and stored as MENTOR_VIEWER_LOGIN /
# MENTOR_VIEWER_PASSWORD in monitoring/.env (git-ignored, mode 600) so the team
# can look it up on the VM; share it with the mentor privately (never in Slack
# channels, issues or the repo).
#
# Talks to Grafana's HTTP API as admin (GRAFANA_ADMIN_PASSWORD from
# monitoring/.env). Grafana stays bound to 127.0.0.1:3000; run this on the VM.
#   GRAFANA_URL=http://127.0.0.1:3010 bash monitoring/create_viewer.sh mentor   # another instance
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-$DIR/.env}"
GRAFANA_URL="${GRAFANA_URL:-http://127.0.0.1:3000}"

login="${1:-}"
reset=0
[ "${2:-}" = "--reset-password" ] && reset=1
if [ -z "$login" ] || [[ ! "$login" =~ ^[A-Za-z0-9._-]{3,40}$ ]] || { [ -n "${2:-}" ] && [ "$reset" = 0 ]; }; then
    echo "usage: bash monitoring/create_viewer.sh <login> [--reset-password]   (login: 3-40 of A-Za-z0-9._-)" >&2
    exit 64
fi
[ -f "$ENV_FILE" ] || { echo "ERROR: $ENV_FILE not found (run monitoring/setup.sh first)" >&2; exit 1; }

env_get() {
    sed -n "s/^[[:space:]]*$1=//p" "$ENV_FILE" | tail -n 1 |
        sed -e 's/[[:space:]]*$//' -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/"
}
admin_pw="$(env_get GRAFANA_ADMIN_PASSWORD)"
[ -n "$admin_pw" ] && [ "$admin_pw" != "change-me" ] || { echo "ERROR: GRAFANA_ADMIN_PASSWORD missing in $ENV_FILE" >&2; exit 1; }

# The admin credentials go to curl on stdin, not on the command line (ps).
api() {  # method path [json-body]
    local method="$1" path="$2" body="${3:-}"
    local args=(-sS -m 15 -K - -X "$method" -H "Content-Type: application/json" -w '\n%{http_code}')
    [ -n "$body" ] && args+=(--data-binary "$body")
    printf 'user = "admin:%s"\n' "$admin_pw" | curl "${args[@]}" "$GRAFANA_URL$path"
}
# api sets HTTP_BODY / HTTP_CODE
call() {
    local out
    out="$(api "$@")" || { echo "ERROR: cannot reach Grafana at $GRAFANA_URL" >&2; exit 1; }
    HTTP_CODE="${out##*$'\n'}"
    HTTP_BODY="${out%$'\n'*}"
}
json_get() { python3 -c 'import json,sys; print(json.load(sys.stdin).get(sys.argv[1], ""))' "$1"; }
json_obj() { python3 -c 'import json,sys; print(json.dumps(dict(zip(sys.argv[1::2], sys.argv[2::2]))))' "$@"; }

call GET "/api/users/lookup?loginOrEmail=$login"
case "$HTTP_CODE" in
    200) user_id="$(printf '%s' "$HTTP_BODY" | json_get id)"; existed=1 ;;
    404) existed=0 ;;
    401|403) echo "ERROR: Grafana rejected the admin credentials (HTTP $HTTP_CODE)" >&2; exit 1 ;;
    *) echo "ERROR: user lookup failed (HTTP $HTTP_CODE): $HTTP_BODY" >&2; exit 1 ;;
esac

new_password=""
if [ "$existed" = 0 ]; then
    new_password="$(head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 20)"
    body="$(json_obj name "$login" email "$login@team24.invalid" login "$login" password "$new_password")"
    call POST /api/admin/users "$body"
    [ "$HTTP_CODE" = 200 ] || { echo "ERROR: could not create user (HTTP $HTTP_CODE): $HTTP_BODY" >&2; exit 1; }
    user_id="$(printf '%s' "$HTTP_BODY" | json_get id)"
elif [ "$reset" = 1 ]; then
    new_password="$(head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 20)"
    call PUT "/api/admin/users/$user_id/password" "$(json_obj password "$new_password")"
    [ "$HTTP_CODE" = 200 ] || { echo "ERROR: could not reset the password (HTTP $HTTP_CODE): $HTTP_BODY" >&2; exit 1; }
fi

# Viewer in the main org, whatever the instance's default role is.
call PATCH "/api/org/users/$user_id" '{"role":"Viewer"}'
if [ "$HTTP_CODE" != 200 ]; then
    call POST /api/org/users "$(json_obj loginOrEmail "$login" role Viewer)"
    [ "$HTTP_CODE" = 200 ] || { echo "ERROR: could not set the Viewer role (HTTP $HTTP_CODE): $HTTP_BODY" >&2; exit 1; }
fi

if [ -n "$new_password" ]; then
    # Replace or append, keeping the file private.
    umask 077
    tmp="$(mktemp "$ENV_FILE.XXXXXX")"
    grep -v -e '^MENTOR_VIEWER_LOGIN=' -e '^MENTOR_VIEWER_PASSWORD=' "$ENV_FILE" > "$tmp" || true
    printf 'MENTOR_VIEWER_LOGIN=%s\nMENTOR_VIEWER_PASSWORD=%s\n' "$login" "$new_password" >> "$tmp"
    chmod 600 "$tmp"
    mv "$tmp" "$ENV_FILE"
    cat <<MSG
Grafana Viewer account ready (role: Viewer, read-only).
  login:    $login
  password: $new_password
This password is shown ONCE. It is also stored as MENTOR_VIEWER_PASSWORD in
$ENV_FILE (mode 600, git-ignored). Share it with the mentor privately, then
see docs/m3/monitoring.md for how they reach Grafana (port 3000 on the VM, CMU network/VPN).
MSG
else
    echo "User '$login' already exists and is a Viewer; password unchanged (use --reset-password for a new one)."
fi
