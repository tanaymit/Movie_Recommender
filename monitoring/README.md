# Monitoring (Milestone 3)

Prometheus + Grafana + Alertmanager on the team VM, fed by a Kafka exporter
that reads `movielog24` (the graders' view of our availability, which is how
the course measures it) and by a blackbox probe of our own service.

Everything listens on **127.0.0.1 only**. Nothing here touches the production
container `team24-rec-8082`; the stack only reads from it over HTTP.

## What runs

| Container | Image | Port (host) | Role |
|---|---|---|---|
| `team24-mon-kafka-tunnel` | built from `tunnel/Dockerfile` (alpine 3.22.1) | 127.0.0.1:9108 (exporter) | SSH forward to the course broker, reconnects forever with backoff |
| `team24-mon-kafka-exporter` | built from `kafka_exporter/Dockerfile` (python 3.12.15) | via the tunnel's namespace | consumes `movielog24` as group `team24-monitor`, exposes `team24_kafka_*` |
| `team24-mon-blackbox` | `prom/blackbox-exporter:v0.27.0` | 127.0.0.1:9115 | probes `GET /recommend/120934` and `GET /health` every 30s |
| `team24-mon-prometheus` | `prom/prometheus:v3.5.0` | 127.0.0.1:9090 | scrapes everything, evaluates alerts, 30d retention |
| `team24-mon-alertmanager` | `prom/alertmanager:v0.28.1` | 127.0.0.1:9093 | routes alerts to Slack / e-mail, Watchdog to the heartbeat URL |
| `team24-mon-grafana` | `grafana/grafana:12.1.1` | 127.0.0.1:3000 | dashboard "Team 24 — Recommendation Service" |

Data lives in named volumes `team24-mon-prometheus-data`,
`team24-mon-grafana-data`, `team24-mon-alertmanager-data` and
`team24-mon-exporter-state` (the frozen drift reference). Container logs
rotate (json-file, 3 x 10 MB).

**Tunnel networking.** The broker advertises itself as `localhost:9092`, so
after bootstrap a client connects to *its own* localhost. The exporter
therefore runs with `network_mode: service:kafka-tunnel`: it shares the
tunnel container's network namespace and sees the forward on localhost.
Compared with host networking this does not take the host's 127.0.0.1:9092
(teammates can still run `scripts/ssh_tunnel.sh` for ingest), and the
exporter is reachable only from the compose network and 127.0.0.1:9108. The
tunnel's `ssh` runs in a loop inside the container (the container itself
never exits), because restarting a container whose namespace another
container shares cuts the exporter off. If it restarts anyway (OOM,
`docker restart`, daemon restart) the exporter notices that its namespace
has only `lo` left, exits with code 3, and `restart: unless-stopped` starts
it again inside the tunnel's new namespace (about a minute; see "Failure
modes").

The key is bind-mounted read-only from `KAFKA_TUNNEL_KEY` (never copied into
the repo or an image). It is mode 600, so the tunnel runs as the key owner's
uid (`TUNNEL_UID`, 1002 on our VM).

**Alerting choice.** Prometheus rules + Alertmanager, not Grafana alerting:
the rules live in one reviewed file (`prometheus/alerts.yml`) with unit tests
(`promtool test rules`), they keep working if Grafana is down, and the
receiver URLs / SMTP password are the only secrets (kept in `.env`).

## Start / stop

```bash
bash monitoring/setup.sh          # first run creates monitoring/.env (mode 600, random Grafana password), checks alert delivery is configured, runs promtool tests, then up -d --build
ALLOW_NO_NOTIFICATIONS=1 bash monitoring/setup.sh   # (re)start even though no Slack/e-mail receiver is set yet
bash monitoring/send_test_alert.sh   # push a TestAlert through Alertmanager and check it was delivered
# KAFKA_TUNNEL_KEY=/path/to/mlip-tunnel-key bash monitoring/setup.sh   # if the key is not at <repo>/mlip-tunnel-key

docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env ps
docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env logs -f kafka-exporter
docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env down     # stop (keeps data volumes)
bash monitoring/test_rules.sh      # promtool: config syntax + alert rule tests
curl -s -X POST localhost:9090/-/reload   # reload prometheus.yml / alerts.yml after edits
```

The cost and genre-drift metrics need movie metadata: `setup.sh` mounts
`MOVIES_JSONL` (default `/path/to/data/raw/movies.jsonl`, set it
in `monitoring/.env` otherwise) read-only into the exporter. If the file is
missing it warns and mounts an empty one, so every play shows as unpriced
(LicenseCostBlind fires after 30 min) instead of Docker creating a directory.

Config changes take effect on every `setup.sh` run: it hashes each service's
config files (Prometheus rules and scrape config, Alertmanager, blackbox,
Grafana provisioning and dashboards) into the container label
`team24.config_hash`, so `up -d` recreates exactly the services whose files
changed. (A plain `up -d` does not: `git pull` gives a bind-mounted single
file a new inode, and the container keeps showing the old file.) The script
then waits for `/-/ready` and prints how many rules Prometheus loaded.


Run docker as `sg docker -c "..."` if your shell is not in the docker group yet.

## Open the dashboard from a laptop

- `ssh -L 3000:localhost:3000 -L 9090:localhost:9090 <andrewid>@17645-team24.isri.cmu.edu`, then http://localhost:3000
- or in VS Code Remote-SSH: Ports panel, forward 3000 (and 9090/9093 if wanted).

Log in as `admin` with `GRAFANA_ADMIN_PASSWORD` from `monitoring/.env` on the
VM. Anonymous access and sign-up are off.

**Mentor access.** Set `GRAFANA_BIND=0.0.0.0` in `monitoring/.env` and rerun
`bash monitoring/setup.sh` (recreates only Grafana). Grafana is then at
http://17645-team24.isri.cmu.edu:3000, reachable from the CMU network or the
CMU VPN; login is still required. On the VM run
`bash monitoring/create_viewer.sh <login>`: it creates a read-only Viewer user
through Grafana's API (idempotent), prints a random password **once** and
stores it as `MENTOR_VIEWER_PASSWORD` in `monitoring/.env` (git-ignored).
Share it privately. `--reset-password` issues a new one. With the default
`GRAFANA_BIND=127.0.0.1` the mentor would instead need an SSH tunnel and a VM
account; see `docs/m3/monitoring.md`, which also says what to screenshot.

## Dashboard rows

1. **Availability & traffic (Kafka)**: success ratio (stat + series), 24h/7d availability, requests/min by status, errors by reason, grader p50/p95, our probe, firing alerts.
2. **Service internals (`/metrics`)**: requests and p95 by route, profile fetch outcomes, live model table, model age, list length. *No data until the recommender exposes `/metrics`* (target `recommender` is down with 404 until then; expected).
3. **Model quality**: personalization ratio; **online accuracy** (rolling-hour hit rate with its alert line, current value, requests scored). Live since the exporter computes it (below).
4. **Cost**: licence cost per hour (all / attributed), 24h cost, cost per play (1h), attributed share, **LLM tokens (24h) = 0 by design**, cost per play vs its 24h average and the alert line, plays per minute (priced / unpriced / attributed).
5. **Data drift**: event mix, rating distribution, signups/min, consumer lag; **drift score per feature vs the 0.2 threshold**, features currently drifting, reference-baseline progress.
6. **Monitoring pipeline & model health**: exporter connected, consumer progress age, poison batches / skipped messages, model `/health`, alert delivery counts, Watchdog heartbeat, firing alerts over time, malformed (by reason) and future-dated messages, exporter errors, server vs grader p95, cold-start popularity share.

The dashboard is provisioned from `grafana/dashboards/team24-recommendation.json`.
UI edits are allowed but are lost on re-provisioning: export the JSON
(Share, Export) and commit it.

## Metric contract

Produced by the Kafka exporter (`kafka_exporter/`, logic in `parsing.py`, tests in `tests/test_monitoring_kafka_exporter.py`):

| Metric | Type | Meaning |
|---|---|---|
| `team24_kafka_recommendation_requests_total{status}` | counter | grader requests by status: "0" (no response), 200, 400, 404, 408, 429, 500, 502, 503, 504; anything else is "other" (bounded cardinality) |
| `team24_kafka_recommendation_errors_total{reason}` | counter | non-200 by reason: refused, reset, timeout, other |
| `team24_kafka_recommendation_latency_ms` | histogram | grader-logged latency of 200s (buckets 10..2000) |
| `team24_kafka_personalization_ratio` | gauge | distinct result lists / 200 requests, sliding 5 min of event time (NaN = no 200 in the window) |
| `team24_kafka_personalization_window_items` | gauge | 200 requests in that window (bounded: 50,000) |
| `team24_kafka_events_total{type}` | counter | watch, rate, recommendation, create_account, malformed |
| `team24_kafka_malformed_total{reason}` | counter | oversize (> 16 KB, dropped before parsing), unparsed |
| `team24_kafka_future_events_total` | counter | event time > 10 min ahead of the wall clock: counted, time ignored |
| `team24_kafka_rating_total{rating}` | counter | ratings 1..10 |
| `team24_kafka_last_event_timestamp_seconds` | gauge | event time of the newest plausible message |
| `team24_kafka_consumer_lag_messages` | gauge | end offset - max(committed, consumed) summed over partitions, from a separate client every 15 s (NaN = unknown) |
| `team24_kafka_exporter_connected` | gauge | 1 while polls succeed and the broker answered in the last 60 s |
| `team24_kafka_exporter_last_progress_timestamp_seconds` | gauge | last time records were delivered or the consumer was caught up |
| `team24_kafka_exporter_last_broker_contact_timestamp_seconds` | gauge | last successful broker round trip |
| `team24_kafka_poll_errors_total{error}` | counter | exceptions from `poll()`, by exception class |
| `team24_kafka_batch_decode_errors_total{partition}` | counter | failed attempts to decode a record batch |
| `team24_kafka_poison_batches_total{partition}` | counter | undecodable batches skipped after `POISON_RETRIES` (5) attempts |
| `team24_kafka_skipped_messages_total{partition}` | counter | messages in those batches (missing from the grader view) |

Expected from the recommender's `/metrics` (scraped as job `recommender` at
`host.docker.internal:8082`, i.e. the host): `team24_requests_total{route}`,
`team24_request_latency_seconds{route}` (histogram),
`team24_recommendation_list_length`, `team24_profile_fetch_total{outcome}`, `team24_profile_lookup_total{source}`,
`team24_model_info{model,model_version,cold_start_version}` (gauge = 1),
`team24_model_loaded_timestamp_seconds`.

### Accuracy, cost and drift (continuous, same exporter)

Computed by `kafka_exporter/continuous.py` while the stream is consumed (tests: `tests/test_monitoring_continuous.py`). They reuse the offline M2 definitions, and the tests check that they give the same numbers as `pipeline.online.evaluate` (W6) and `pipeline.cost.summarize` (W7) on random streams.

| Metric | Type | Meaning |
|---|---|---|
| `team24_online_accuracy{metric="hit_rate_60m"}` | gauge 0..1 | W6 Hit@20 over the last hour of matured requests: a valid status-200 request (<= 600 ms, well-formed list) is a hit when the user starts (minute-1 watch) a listed movie within 60 min, strictly after the request and before their next request (any status). Absent until 200 requests matured (`ACCURACY_MIN_ELIGIBLE`) |
| `team24_online_accuracy_eligible_requests_total`, `_hit_requests_total` | counters | the same numerator/denominator, restart-safe: `increase(hits[1h]) / increase(eligible[1h])` |
| `team24_online_accuracy_window_eligible_requests`, `_pending_requests` | gauges | requests behind the rate; users with a request still open |
| `team24_online_accuracy_evicted_requests_total`, `_out_of_order_requests_total` | counters | open requests dropped unscored because the 200,000-user cap was hit; requests older than the user's newest (ignored) |
| `team24_license_cost_usd_total` | counter (USD) | licence cost of started plays (all plays), from `license_cost` in `movies.jsonl` |
| `team24_license_plays_total{priced}` | counter | started plays; `priced="false"` = movie missing from the table or without a valid cost (counted, never charged as $0) |
| `team24_license_attributed_cost_usd_total`, `team24_license_attributed_plays_total` | counters | the part of the above for movies in the user's last status-200 list served <= 24 h before (W7's attribution) |
| `team24_llm_tokens_total{model="none"}` | counter | always 0: no component calls an LLM; a future LLM adds its own `model` label |
| `team24_license_movies_priced`, `team24_license_movie_table_loaded_timestamp_seconds` | gauges | size and load time of the movie table (reloaded every 5 min when the file changed) |
| `team24_drift_score{source="kafka",feature}` | gauge | total variation distance, last hour vs the frozen reference. Features: `event_type`, `rating`, `request_user_bucket` (user id // 100000), `watched_genre`, `watched_top_movies` (share of plays in the reference's top-100 movies). Absent while there is no reference or fewer than 100 samples |
| `team24_drift_flag{source,feature}`, `team24_drift_noise_p99`, `team24_drift_window_samples` | gauges | W5 verdict (score >= 0.2 **and** above the permutation-null 99th percentile + 0.02), that noise level, samples in the hour |
| `team24_drift_threshold`, `team24_drift_reference_progress`, `team24_drift_reference_persisted` | gauges | threshold; share of the baseline collected (1 = frozen); 1 when the reference is on the state volume |

**Definitions and bounds.**

- *Play* = a watch event for minute 1 (`PLAY_START_MINUTE`, the same play-start proxy as W6), counted once per (user, movie) while a 2 h duplicate filter (cap 500,000 entries) remembers it. W7 counts the first segment it sees per pair, which on a snapshot also charges films already running when the snapshot began (66k of the 82k "plays" in the 2026-10-25 snapshot); a live exporter sees the real starts. Prices are `license_cost` (W7), falling back to `cost`.
- Accuracy keeps one pending request per user (a newer request supersedes the older one, as in W6), capped at 200,000 users, oldest evicted and counted, never scored; outcomes live in 60 one-minute buckets. A request is final when the user's next request arrives or event time passes +60 min, so the rate lags by up to an hour. Event time is the max over partitions; per-partition skew of seconds is harmless.
- Attribution keeps one (time, list) per user as an array of 32-bit hashes (~100 B), capped at 300,000 users. Exporter memory is ~60 MB worst case; its limit is 384 MB.
- Events more than `MAX_FUTURE_SECONDS` ahead of the clock never reach these trackers (same guard as the rest of the exporter), so a 2099 line cannot mature every open request.
- Rating events do not count as hits (W6 uses watches only).

**Drift reference.** The first `DRIFT_BASELINE_SECONDS` (6 h) of event time after the exporter first starts are accumulated and then **frozen** to `/state/drift_reference.json` on the named volume `team24-mon-exporter-state` (atomic write; a half-built baseline is checkpointed every 10 min and resumed after a restart, a frozen one is just reloaded, so restarts never reset it). Why not a committed file: the only committed M2 artefact (`evaluation/results/m2/kafka_drift_*.json`) holds distances, not the counts needed to recompute them, and the counts must come from the same exporter code (genre mapping, top-100 set) to be comparable. Why 6 h: long enough for a stable mix (W5 saw TV 0.0001-0.018 between 1 h windows), short enough to alert on day one; a diurnal pattern would need 24 h (`DRIFT_BASELINE_SECONDS=86400`). The reference includes whatever E1 was doing in those hours.

*Re-baseline drift* (after a deliberate change such as a new user population): delete the file and restart; the next 6 h build a new reference (drift scores and DataDriftDetected are silent meanwhile, the "Reference baseline" panel shows progress):

```bash
docker run --rm -v team24-mon-exporter-state:/state alpine rm -f /state/drift_reference.json
docker restart team24-mon-kafka-exporter
```

Current window and reference use the same code path: a feature value never seen in the reference counts as drift (TV counts the mass on unseen categories), which is the desired behaviour for a new genre or rating scale.

## Alerts

Rules in `prometheus/alerts.yml`, unit tests (at least one per rule) in
`prometheus/alerts_test.yml`, run by `bash monitoring/test_rules.sh`.

| Alert | Condition | Severity |
|---|---|---|
| Watchdog | always firing; routed only to `HEARTBEAT_URL` (dead man's switch) | none |
| GraderSuccessRateLow | status-200 share of Kafka requests < 95% over 5m, for 2m | critical |
| GraderNoRequests | no recommendation events in 5m while other events arrive, for 1m | warning |
| KafkaExporterStale | exporter target down/absent, or no Kafka events in 10m (tunnel, exporter, or undecodable batch), for 1m | warning |
| ExporterStalled | no consumer progress for 5m, or lag > 20,000 and growing over 10m; for 5m | warning |
| KafkaPoisonBatchSkipped | any undecodable batch skipped in the last 15m | warning |
| KafkaMalformedRatioHigh | malformed share of Kafka messages > 5% over 15m (normal ~0.05%), for 5m | warning |
| ServerLatencyHigh | our server-side p95 (`team24_request_latency_seconds`) > 300 ms over 5m, for 5m (normally ~20 ms) | critical |
| RecommenderDown | our blackbox probe of `/recommend` failing for 2m | critical |
| ModelDegraded | `/health` not matching `"status": *"ok"` for 5m | critical |
| PersonalizationLow | personalization ratio < 0.10, **or NaN** (no 200s to measure), for 15m | warning |
| OnlineAccuracyDrop | rolling-hour hit rate < 0.8 x its 24 h median, or < 0.30, for 30m | warning |
| LicenseCostSpike | mean licence cost per play over 1h > 1.5 x the 24 h average (and > 500 plays in the hour), for 1h | warning |
| LicenseCostBlind | > 50% of started plays unpriced over 1h (movies.jsonl missing or stale), for 30m | warning |
| DataDriftDetected | `team24_drift_flag` = 1 for a feature, for 30m | warning |
| ColdStartPopularityOnly | > 50% of cold-start requests served the plain popularity list over 15m (normally ~10%), for 15m | warning |
| ProfileAPIRateLimited | > 20% of User API profile fetches failed (usually HTTP 429) over 10m, for 10m | warning |

`RecommenderDown` inhibits GraderSuccessRateLow, ServerLatencyHigh and ModelDegraded, so one outage is one page. Critical
alerts repeat every hour while firing, warnings every 3 hours.

### Accuracy, cost and drift alerts: why these thresholds

Each is a warning (nobody is paged at night for a model-quality or cost
trend); `RecommenderDown`, `GraderSuccessRateLow` and `ModelDegraded` stay
critical. Unit tests: `prometheus/alerts_test.yml` (healthy, regression,
low-volume and missing-input cases).

- **OnlineAccuracyDrop.** The hit rate is 0.667 on the 2026-10-25 snapshot (W6); one hour holds ~1,800 matured requests, so its binomial standard error is ~1 point. 0.8 x the 24 h median (~0.53) is a 13-point fall: more than 10 standard errors, far above hour-to-hour wobble, yet a regression we would act on (a bad deploy, popularity fallback, wrong model). `for: 30m` filters a bad scrape or an arm switch. The absolute 0.30 floor (less than half of healthy) exists because a long regression drags its own 24 h median down and would clear the relative branch after ~12 h. The series is absent below 200 matured requests, so a quiet night does not alert (GraderNoRequests covers silence). Caveat: implicit feedback from simulated graders; a deliberate experiment arm can legitimately move it.
- **LicenseCostSpike.** Mean cost per play is $0.32 (W7) and driven by which movies are played, so it is stable unless the recommended mix changes. 1.5 x over a 24 h baseline is a 50% jump: the model started favouring much more expensive titles, or prices/`movies.jsonl` changed. `for: 1h` plus the 1 h window means two hours of evidence; the 500-plays guard prevents a quiet hour from alerting on a few plays. Per-play (not total) so that traffic volume cannot trigger it. The 24 h baseline includes the spike hour; that slightly delays, never prevents, firing at 1.5x.
- **LicenseCostBlind.** The cost metrics are only meaningful if plays can be priced; a missing movie table makes every play "unpriced" and silences LicenseCostSpike, so this guards the guard (> 50% unpriced for 30 min; normally ~1%).
- **DataDriftDetected.** W5's rule: total variation >= 0.2 (W5's measured same-regime distances were 0.0001-0.018, so 0.2 is a major shift) and above the permutation-null 99th percentile + 0.02 (so high-cardinality features cannot alert on sampling noise). 30 min of persistence stops a single odd window from alerting while still firing within the hour.
- **LLM cost** has no alert: `team24_llm_tokens_total{model="none"}` is 0 by design (the cold start is TF-IDF); the stat turns orange if it ever exceeds 0.

### Alert delivery

Without a receiver, alerts only appear in the UIs and reach nobody, so
`setup.sh` **exits with code 2** when neither Slack nor e-mail is set,
unless `ALLOW_NO_NOTIFICATIONS=1` is in the environment or in
`monitoring/.env` (use that to restart the live stack before the webhook
exists; the warning is still printed). Settings in `monitoring/.env`:

| Variable | What |
|---|---|
| `SLACK_WEBHOOK_URL` | Slack app, Incoming Webhooks, pick the channel; `https://hooks.slack.com/services/...` |
| `ALERT_EMAIL_TO`, `SMTP_SMARTHOST` (host:port), `SMTP_FROM`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_REQUIRE_TLS` | optional e-mail receiver, alone or with Slack |
| `HEARTBEAT_URL` | ping URL of an external dead man's switch, e.g. a free healthchecks.io check (period 5 min, grace 5 min) with its own e-mail/Slack integration. Alertmanager POSTs the Watchdog alert there every 1-2 minutes; when Prometheus, Alertmanager, the VM or its network dies, the pings stop and healthchecks.io alerts you |

`alertmanager/entrypoint.sh` generates the config from these at container
start (secrets go to files in the container's `/tmp`). After editing
`.env`:

```bash
docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env up -d alertmanager
bash monitoring/send_test_alert.sh     # TestAlert -> Slack/e-mail within ~30 s; exit 0 = delivered
```

`send_test_alert.sh` posts a 5-minute TestAlert to Alertmanager's API, waits
for `group_wait`, and compares Alertmanager's own
`alertmanager_notifications_total` / `_failed_total` per integration, so it
also tells you when Slack rejected the webhook. Then check the channel for
`[FIRING] TestAlert` (and `[RESOLVED]` 5 minutes later).

## Failure modes (red-team findings, fixed)

Verified end to end against a throwaway local broker with a copy of the
stack (different project name, ports and volumes).

| Finding | Before | Now |
|---|---|---|
| Quadratic regex on crafted recommendation lines | 92 KB line = 2 s, 690 KB lines froze the consumer past `max_poll_interval_ms`: 31 rebalances in 16 min, lag stuck, `events_total` still rising | Lines > 16 KB are malformed (`oversize`) before any regex; lines with repeated `, status ` skip `pipeline.parsing.parse_line` and use a linear str-splitting parser. Classify time is flat (< 1 ms) from 1 KB to 1 MB; 3 x 690 KB lines + 1,000 ratings consumed in < 5 s, lag 0 |
| Undecodable batch (codec / corrupt) | the consumer was recreated on every error and re-read the same offset forever; lag gauge 0, `connected` flapping, container healthy | batch retried 5 times, then skipped and counted (`poison_batches`, `skipped_messages`); good records before/after it in the same fetch are kept. KafkaPoisonBatchSkipped fires. Snappy decodes (library installed) |
| Lag only measured after successful polls | wedged consumer showed lag 0 | separate client: end offsets - committed/consumed, every 15 s, whatever the poll loop does |
| `connected` set before the first poll | 1 while nothing worked | 1 only while polls succeed and the broker answered in 60 s |
| Tunnel container restart | exporter left in a dead namespace with only `lo`, forever, container "healthy" | exporter exits 3 within ~30 s; Docker restarts it into the new namespace; recovered and caught up ~75 s after `docker restart` |
| Broker unreachable / no progress | invisible | healthcheck (`exporter --healthcheck`, set in the compose file) fails after 5 min without progress or when the broker port is unreachable; the exporter exits after 5 min without broker contact (`EXPORTER_EXIT_AFTER_SECONDS`) so Docker restarts it |
| One 2099-dated line | window never evicted (unbounded memory, ratio frozen ~0.5), `last_event` = 2099 | event times > 10 min ahead of the wall clock are counted (`future_events`) and ignored; window also capped at 50,000 items and moved by every event, so it empties when 200s stop (ratio NaN, which PersonalizationLow handles) |
| Status label | any digit string made a new series (5,000 lines -> 5,002 series) | allow-list of 10 codes, the rest is `other` |
| New partitions | `auto_offset_reset=latest` + 5 min metadata refresh: up to 5 min of a new partition lost | metadata every 30 s; a partition without a committed offset starts at *earliest* (only a brand-new group starts at the end) |

## Resource use

Measured on the VM (4 vCPU, 16 GB) with `docker stats` right after start:
about 180 MB RAM in total (Grafana ~95 MB, Prometheus ~30 MB, exporter
~25 MB, Alertmanager ~19 MB, blackbox ~10 MB, tunnel ~2 MB) and about 3% of
one CPU, mostly the exporter decompressing the stream. Prometheus grows with
its head block, so expect a few hundred MB after a few days. Memory limits are set per
container in the compose file. Prometheus disk use at 15s scrape is small
(tens of MB/day); retention is 30 days.

## Caveats

- Counters restart at 0 when the exporter restarts; `rate()`/`increase()` handle it. On its first start the group starts at the latest offset; after that it resumes from committed offsets. If the group's committed offsets expire (exporter down for longer than the broker's `offsets.retention.minutes`, 7 days by default) it is treated as a new group again.
- Skipped poison batches are lost for the grader view (counted in `team24_kafka_skipped_messages_total`). If they keep coming, the codec changed: add its library to `kafka_exporter/requirements.txt` (`tests/test_kafka_codecs.py` checks all four).
- The poison-batch guard wraps a private method of kafka-python-ng 2.2.x (`Fetcher._unpack_message_set`); `tests/test_monitoring_exporter_hardening.py` fails if an upgrade changes it, and the exporter logs a warning and runs without the guard.
- Accuracy, cost and drift state lives in the exporter's memory (reference: on the state volume). After an exporter restart the hit-rate gauge is absent until 200 requests have matured (up to an hour) and drift needs 100 samples; cost counters restart at 0 (`increase()` handles it). Plays in flight across the restart are priced from `movies.jsonl` as usual, but a play already counted may be counted again if its minute-1 line is re-read.
- A partition that lags another by more than an hour of event time would mature requests before their watches arrive (lower hit rate); in production partitions are within seconds of each other.
- Changing `movies.jsonl` by replacing the file (new inode) needs `docker restart team24-mon-kafka-exporter` (single-file bind mount); in-place rewrites are picked up within 5 minutes.
- The recommender targets (`host.docker.internal:8082` for `/metrics`, `/recommend`, `/health`) may change when the nginx edge proxy lands; the public port stays 8082.
- Availability panels cover only the time the exporter has been running.
- The probe adds one request to user 120934 every 30s to our own logs; filter it out if you compute metrics from the service's own request logs.
