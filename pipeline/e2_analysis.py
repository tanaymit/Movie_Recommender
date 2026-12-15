"""E2 outcomes from logged exposures, grouped by the serving model version."""
import json
import math
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from pipeline.experiment import request_log_paths
from pipeline.snapshot import log_lines, file_info
from pipeline.parsing import parse_line, WatchEvent, RateEvent
from pipeline.cost import load_license_costs


def stamp(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def compare_clusters(groups, numerator, denominator, samples=2000, arms=('control', 'cost_aware')):
    """Ratio of totals, with users as independent clusters (including zero-outcome users).

    `arms` is the pair compared, as (reference, other); `difference` is other - reference.
    It defaults to E2's arms, so E2 callers are unchanged; the fairness audit
    (pipeline/fairness.py) passes protected groups such as ('M', 'F') instead.
    """
    summaries, arrays, variances = {}, {}, {}
    for arm in arms:
        rows = list(groups.get(arm, {}).values())
        a = np.array([[r[numerator], r[denominator]] for r in rows], dtype=float).reshape(-1, 2)
        arrays[arm] = a
        den = float(a[:, 1].sum()) if len(a) else 0
        mean = float(a[:, 0].sum()/den) if den else None
        summaries[arm] = {'users': len(a), 'denominator': den, 'value': mean}
        if len(a) > 1 and den:
            residual = a[:, 0] - mean*a[:, 1]
            variances[arm] = float(np.var(residual, ddof=1) * len(a) / den**2)
    result = dict(summaries)
    if len(variances) != 2:
        return {**result, 'difference': None, 'ci95': None, 'p_value': None}
    diff = summaries[arms[1]]['value'] - summaries[arms[0]]['value']
    se = math.sqrt(sum(variances.values()))
    rng = np.random.default_rng(24)
    draws = []
    for _ in range(samples):
        means = []
        for arm in arms:
            a = arrays[arm]
            sampled = a[rng.integers(len(a), size=len(a))].sum(axis=0)
            means.append(sampled[0]/sampled[1] if sampled[1] else np.nan)
        draws.append(means[1]-means[0])
    finite = np.array(draws)[np.isfinite(draws)]
    return {**result, 'difference': diff,
            'ci95': list(map(float, np.percentile(finite, [2.5, 97.5]))) if len(finite) else None,
            'p_value': math.erfc(abs(diff/se)/math.sqrt(2)) if se else None,
            'test': 'two-sided normal test with user-cluster delta SE; user-cluster bootstrap CI',
            'bootstrap_samples': samples}


def analyse(logs, snapshots, start, end, observation_end, movies, samples=2000):
    begin, finish, observed = map(stamp, (start, end, observation_end))
    if not begin < finish or observed < finish+3600:
        raise ValueError('need start < end and a full hour after end')
    costs = load_license_costs(movies)
    stats = Counter()
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    with tempfile.TemporaryDirectory(prefix='e2-analysis-') as tmp:
        db = sqlite3.connect(str(Path(tmp)/'events.sqlite'))
        db.executescript('''CREATE TABLE requests(id TEXT PRIMARY KEY,uid TEXT,ts REAL,version TEXT,arm TEXT,recs TEXT,selected INT);
        CREATE TABLE plays(uid TEXT,ts REAL,movie TEXT,UNIQUE(uid,ts,movie));
        CREATE TABLE ratings(uid TEXT,ts REAL,movie TEXT,rating REAL,UNIQUE(uid,ts,movie));''')
        for path in request_log_paths(logs):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line); ts = stamp(r['ts'])
                        if not begin <= ts <= observed: continue
                        selected = (ts < finish and r.get('experiment') == 'e2_cost_aware'
                                    and r.get('variant') in ('control','cost_aware'))
                        db.execute('INSERT OR IGNORE INTO requests VALUES(?,?,?,?,?,?,?)',
                                   (r['request_id'], str(r['user_id']), ts, r['model_version'],
                                    r.get('variant'), json.dumps(r['recs']), int(selected)))
                    except (ValueError, KeyError, TypeError):
                        stats['invalid_request_rows'] += 1
            db.commit()
        users = {r[0] for r in db.execute('SELECT DISTINCT uid FROM requests WHERE selected=1')}
        conflicts = {r[0] for r in db.execute('SELECT uid FROM requests WHERE selected=1 GROUP BY uid HAVING COUNT(DISTINCT arm)>1')}
        for line in log_lines(snapshots):
            e = parse_line(line)
            if not isinstance(e, (WatchEvent, RateEvent)) or str(e.user_id) not in users: continue
            ts = stamp(e.timestamp)
            if not begin <= ts <= observed: continue
            if isinstance(e, WatchEvent) and e.minute == 1:
                db.execute('INSERT OR IGNORE INTO plays VALUES(?,?,?)', (str(e.user_id),ts,e.movie_id))
            elif isinstance(e, RateEvent):
                db.execute('INSERT OR IGNORE INTO ratings VALUES(?,?,?,?)', (str(e.user_id),ts,e.movie_id,e.rating))
            stats['outcome_rows'] += 1
            if stats['outcome_rows'] % 100000 == 0: db.commit()
        db.commit()
        db.executescript('CREATE INDEX p_idx ON plays(uid,ts); CREATE INDEX r_idx ON ratings(uid,movie,ts); CREATE INDEX req_idx ON requests(uid,ts);')
        query = '''SELECT uid,ts,version,arm,recs,selected,
                   LEAD(ts) OVER(PARTITION BY uid ORDER BY ts),
                   COUNT(*) OVER(PARTITION BY uid,ts) FROM requests ORDER BY uid,ts'''
        for uid, ts, version, arm, recs, selected, next_ts, ties in db.execute(query):
            if not selected: continue
            if uid in conflicts or ties != 1:
                stats['ambiguous_requests'] += 1; continue
            until = min(ts+3600, next_ts) if next_ts is not None else ts+3600
            shown = set(json.loads(recs)); hits = 0; rated_movies = set()
            outcome = Counter(requests=1)
            for play_ts, movie in db.execute('SELECT ts,movie FROM plays WHERE uid=? AND ts>? AND ts<=? AND (? IS NULL OR ts<?)', (uid,ts,until,next_ts,next_ts)):
                if movie not in shown: continue
                hits = 1; outcome['plays'] += 1
                if movie in costs:
                    outcome['cost_sum'] += costs[movie]; outcome['priced_plays'] += 1
                else: outcome['unpriced_plays'] += 1
                rating = db.execute('SELECT rating FROM ratings WHERE uid=? AND movie=? AND ts>=? AND ts<=? AND (? IS NULL OR ts<?) ORDER BY ts LIMIT 1', (uid,movie,play_ts,until,next_ts,next_ts)).fetchone()
                if rating and movie not in rated_movies:
                    rated_movies.add(movie)
                    outcome['rating_sum'] += rating[0]; outcome['ratings'] += 1
            outcome['hits'] = hits
            for stratum in ('pooled', version): groups[stratum][arm][uid].update(outcome)
        db.close()
    result = {}
    for version, arms in groups.items():
        result[version] = {
            'hit_at_20': compare_clusters(arms, 'hits', 'requests', samples),
            'license_cost_per_play': compare_clusters(arms, 'cost_sum', 'priced_plays', samples),
            'rating_of_watched_recommendations': compare_clusters(arms, 'rating_sum', 'ratings', samples),
            'counts': {arm: dict(sum(values.values(), Counter())) for arm, values in arms.items()}}
    return {'experiment':'e2_cost_aware', 'start':start, 'end':end, 'observation_end':observation_end,
            'strata': result, 'stats': dict(stats), 'inputs':[file_info(p) for p in snapshots],
            'method':'Logged exposures; latest request attribution; 60 min; played recommendations only for ratings; user-cluster inference.',
            'limitations':['Requires verified Kafka coverage through observation_end.',
                           'Request log records app responses; edge fallback can differ.',
                           'Ratings are self-selected; absent ratings are not zero.',
                           'Per-version tests are exploratory; pooled cost is primary.']}


def add_arguments(p):
    p.add_argument('--request-log', nargs='+', required=True)
    p.add_argument('--snapshot', nargs='+', required=True)
    p.add_argument('--start', required=True); p.add_argument('--end', required=True)
    p.add_argument('--observation-end', required=True); p.add_argument('--movies', required=True)
    p.add_argument('--output', required=True)


def run(args):
    result=analyse(args.request_log,args.snapshot,args.start,args.end,args.observation_end,args.movies)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['strata'],indent=2,allow_nan=False))
    return result
