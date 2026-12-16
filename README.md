# Movie Recommender

A movie recommendation service built to run in production, not just in a notebook. It serves
personalized recommendations to a simulated streaming platform of roughly 1 million users and
20,000 movies, learning continuously from a live stream of viewing and rating events.

```
GET /recommend/<user_id>   ->  movie1,movie2,...,movie20
```

Responses come back in single-digit milliseconds, well inside the 600 ms budget.

## What makes it interesting

Most of the work here is not the model. The model is a few hundred lines; the rest is everything
needed to trust it in production:

- **Learns continuously.** A nightly job pulls new events off a Kafka stream, retrains, and ships
  the new model only if it clears an offline quality gate.
- **Deploys without downtime.** New versions start alongside the old one, get verified, then take
  over behind an nginx edge. If verification fails, it rolls back on its own.
- **Keeps answering when things break.** The edge serves a popularity fallback if the app is slow
  or erroring, and a watchdog restarts stopped containers.
- **Measures its own decisions.** A/B experiments run on live traffic, split by user ID, with every
  request recording which variant served it.
- **Checks itself for harm.** Age-appropriate filtering so minors are not shown R/NC-17 titles,
  diversity controls so a handful of blockbusters do not take over every list, and filtering of
  injected junk events before they reach training.

## How it works

```
Kafka events  ->  ingest + quality gate  ->  train  ->  offline gate  ->  blue/green deploy
                                                                               |
                      request log  <-  nginx edge  <-  Flask app  <-  model + cold start
                            |
                      experiments, audits, Prometheus metrics
```

**Recommending.** A content-based model (TF-IDF over movie metadata with a popularity prior) ranks
titles for users it knows. Users it has never seen fall through to a cold-start path that ranks from
their profile, so new users get something useful immediately rather than a generic top-20.

**Serving.** Flask behind gunicorn in a container, with an nginx edge in front. Model files are
mounted rather than baked into the image, so a retrained model needs only a restart.

**Filtering.** Age and safety filters run last, after every other step including the error-path
fallback, because the fallback list itself contained restricted titles. The recommender over-fetches
candidates and refills, so a filtered list is still a full 20 titles.

## Stack

Python, Flask, gunicorn, scikit-learn, NumPy/SciPy, Kafka, Docker, nginx, Prometheus, Grafana, SQLite.

## Layout

| Path | What's in it |
|---|---|
| `serving/` | Flask app, model loading, safety and diversity filters, request log, metrics |
| `models/` | The recommenders: content-based, collaborative filtering, hybrid, cold start, popularity |
| `pipeline/` | Ingest, data quality, train/tune/evaluate, promote, audits (one CLI) |
| `evaluation/` | Offline eval harness and the safety/security/feedback audits |
| `deploy/` | nginx config, gunicorn config, service verification, watchdog, cron installers |
| `monitoring/` | Prometheus, Alertmanager, Grafana, and a Kafka metrics exporter |
| `scripts/` | Retrain-and-deploy, blue/green deploy, data fetch, operational drills |
| `tests/` | ~1000 tests |
| `docs/m3/experiments/` | Pre-registered experiment definitions, read by the retrain guard |

## Running it

```bash
pip install -r requirements.txt

# train a model from local data
python -m pipeline run --model b --version "$(date -u +%Y%m%dT%H%M%SZ)"

# serve it
docker build -t movie-recommender .
docker run -d -p 8082:8082 -v /path/to/models:/models:ro movie-recommender

curl localhost:8082/recommend/12345
curl localhost:8082/health
```

`python -m pipeline --help` lists the pipeline steps (ingest, split, train, tune, evaluate, promote,
quality, fairness, safety-list, youth-audit, and others).

Tests:

```bash
pytest -q
```

## Notes

Built as a team project for CMU 17-645 (Machine Learning in Production). This is a consolidated copy
of the code I worked on, with coursework reports and graded artifacts removed. The data source is a
course-provided event stream and API, so the service needs those to run end to end; the code, tests
and pipeline all stand on their own.

My own main contributions were the content-based model and evaluation pipeline, the safety filtering
work, and the availability and incident-response tooling.
