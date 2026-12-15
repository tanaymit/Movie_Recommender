"""The provisioned Grafana dashboard is valid JSON and shows the hardening metrics."""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MON = os.path.join(ROOT, "monitoring")


def test_dashboard_has_panels_for_hardening_metrics():
    with open(os.path.join(MON, "grafana", "dashboards", "team24-recommendation.json")) as f:
        dash = json.load(f)
    exprs = " ".join(t.get("expr", "") for p in dash["panels"] for t in p.get("targets", []))
    for metric in ("team24_kafka_poison_batches_total", "team24_kafka_skipped_messages_total",
                   "team24_kafka_malformed_total", "team24_kafka_future_events_total",
                   "team24_kafka_exporter_connected",
                   "team24_kafka_exporter_last_progress_timestamp_seconds",
                   'ALERTS{alertstate="firing"', 'probe_success{job="blackbox-health"}'):
        assert metric in exprs, metric
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))


def _dashboard():
    with open(os.path.join(MON, "grafana", "dashboards", "team24-recommendation.json")) as f:
        return json.load(f)


def test_accuracy_cost_drift_panels_read_the_exporter_metrics_and_are_no_placeholders():
    dash = _dashboard()
    exprs = " ".join(t.get("expr", "") for p in dash["panels"] for t in p.get("targets", []))
    for metric in ('team24_online_accuracy{metric="hit_rate_60m"}', "team24_license_cost_usd_total",
                   "team24_license_attributed_cost_usd_total", "team24_license_plays_total",
                   "team24_llm_tokens_total", "team24_drift_score", "team24_drift_threshold",
                   "team24_drift_flag", "team24_drift_reference_progress"):
        assert metric in exprs, metric
    assert not [p["title"] for p in dash["panels"] if "PLACEHOLDER" in p.get("description", "")]


def test_panels_do_not_overlap():
    cells = {}
    for p in _dashboard()["panels"]:
        g = p["gridPos"]
        for x in range(g["x"], g["x"] + g["w"]):
            for y in range(g["y"], g["y"] + g["h"]):
                assert (x, y) not in cells, (p["title"], cells[(x, y)])
                cells[(x, y)] = p["title"]
        assert g["x"] + g["w"] <= 24
