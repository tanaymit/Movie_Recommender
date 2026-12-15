#!/usr/bin/env bash
#
# Availability evidence for M3 task 12.
#
# Grading needs the recommendation service to be >= 70% available in the 72 h
# before submission and the 96 h after (bonus at >= 99% over the whole 7-day
# window). The course assesses this from the public Kafka log, so this script
# measures exactly that view rather than our own server's telemetry: the
# kafka_exporter reads `movielog24` and counts every request the graders made,
# by response status.
#
#   availability = status-200 requests / all requests, over the window
#
# It also records two things a reader needs in order to trust the number:
#   - exporter coverage (avg_over_time(up[window])): the availability panels
#     only cover the time the exporter was actually running, so a number from
#     a partially-covered window would overstate availability
#   - the full per-status breakdown, so "what were the failures" is answerable
#     rather than hidden inside one ratio
#
# Usage (on the VM, where Prometheus is on 127.0.0.1:9090):
#   bash scripts/availability_evidence.sh [--output FILE] [--prom URL]
#
# Writes JSON to stdout, or to --output, and a human summary to stderr.

set -uo pipefail

PROM="${PROM_URL:-http://127.0.0.1:9090}"
OUTPUT=""

while (( $# )); do
    case "$1" in
        --output) OUTPUT="${2:?--output needs a path}"; shift 2 ;;
        --prom) PROM="${2:?--prom needs a URL}"; shift 2 ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

REQ_METRIC='team24_kafka_recommendation_requests_total'

q() {
    curl -sS --max-time 30 --get --data-urlencode "query=$1" "$PROM/api/v1/query" 2>/dev/null
}

scalar() {
    q "$1" | python3 -c '
import sys, json
try:
    r = json.load(sys.stdin)["data"]["result"]
except Exception:
    print(""); sys.exit(0)
print(r[0]["value"][1] if r else "")
' 2>/dev/null
}

ratio_pct() {   # $1 = window, e.g. 72h
    scalar "sum(increase(${REQ_METRIC}{status=\"200\"}[$1])) / sum(increase(${REQ_METRIC}[$1])) * 100"
}

python3 - "$PROM" "$REQ_METRIC" "${OUTPUT}" <<'PY'
import json, subprocess, sys, urllib.parse, urllib.request

prom, metric, output = sys.argv[1], sys.argv[2], sys.argv[3]

def query(expr):
    url = f"{prom}/api/v1/query?" + urllib.parse.urlencode({"query": expr})
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)["data"]["result"]

def one(expr):
    r = query(expr)
    return float(r[0]["value"][1]) if r else None

def by_status(window):
    out = {}
    for s in query(f"sum by (status) (increase({metric}[{window}]))"):
        out[s["metric"].get("status", "?")] = float(s["value"][1])
    return {k: v for k, v in sorted(out.items(), key=lambda kv: -kv[1]) if v > 0}

report = {"source": "Kafka movielog24 via kafka_exporter (the graders' view)",
          "metric": metric,
          "prometheus": prom,
          "generated_at_utc": subprocess.run(
              ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"],
              capture_output=True, text=True).stdout.strip(),
          "windows": {}}

for window in ("24h", "72h", "7d"):
    ok = one(f'sum(increase({metric}{{status="200"}}[{window}]))')
    total = one(f"sum(increase({metric}[{window}]))")
    pct = one(f'sum(increase({metric}{{status="200"}}[{window}])) '
              f"/ sum(increase({metric}[{window}])) * 100")
    # The README warns that availability panels only cover the time the
    # exporter ran: report it so a partially covered window is visible.
    coverage = one(f'avg_over_time(up{{job=~".*kafka.*"}}[{window}])')
    report["windows"][window] = {
        "availability_pct": pct,
        "requests_total": total,
        "requests_200": ok,
        "requests_non_200": (total - ok) if (total is not None and ok is not None) else None,
        "exporter_coverage_fraction": coverage,
        "by_status": by_status(window),
    }

w72 = report["windows"]["72h"]["availability_pct"]
w7d = report["windows"]["7d"]["availability_pct"]
report["grading"] = {
    "requirement_72h_before_submission_pct": 70,
    "requirement_met": (w72 is not None and w72 >= 70),
    "bonus_7d_pct": 99,
    "bonus_met": (w7d is not None and w7d >= 99),
}

text = json.dumps(report, indent=2)
if output:
    with open(output, "w") as f:
        f.write(text + "\n")
    print(f"written to {output}", file=sys.stderr)
else:
    print(text)

for window, d in report["windows"].items():
    pct, cov = d["availability_pct"], d["exporter_coverage_fraction"]
    print(f"{window:>4}: {pct:.4f}% available "
          f"({d['requests_200']:,.0f}/{d['requests_total']:,.0f} status 200, "
          f"exporter coverage {cov:.3f})" if pct is not None else f"{window}: NO DATA",
          file=sys.stderr)
print(f"72h requirement (>=70%): {'PASS' if report['grading']['requirement_met'] else 'FAIL'}",
      file=sys.stderr)
print(f"7d bonus       (>=99%): {'PASS' if report['grading']['bonus_met'] else 'FAIL'}",
      file=sys.stderr)
PY
