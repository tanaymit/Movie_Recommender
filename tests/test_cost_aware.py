import json
import pytest
from models.cost_aware import CostAwareRanker
from models.model_b.content_based import ContentBasedRecommender
from serving.experiments import Experiment
from serving.model_loader import Recommender
from serving.config import ServingConfig
from serving.app import create_app
from pipeline import promote, train, split


def test_known_scope_and_stability():
    e = Experiment.from_spec('e2', 'control:50,cost_aware:50', scope='known')
    assert e.enrolls(False) and not e.enrolls(True)
    assert e.assign('123') == e.assign('123')


def test_reranking_changes_membership_and_missing_is_not_free():
    r = CostAwareRanker({'expensive': 100, 'cheap': 1}, 1)
    assert r.rank([('expensive', 1), ('unknown', .9), ('cheap', .8)], 1) == ['cheap']
    for bad in (-1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            CostAwareRanker({'a': 1}, bad)


def test_scored_candidates_exclude_seen_and_match_scores(data_dir, toy_train):
    m = ContentBasedRecommender(); m.train(toy_train)
    for uid in m.user2idx:
        rows = m.scored_candidates(uid)
        if rows:
            assert [mid for mid, score in rows] == m.recommend(uid, n=200)
            assert not set(mid for mid, score in rows) & {m.movie_ids[i] for i in m.user_seen[m.user2idx[uid]]}
    assert m.scored_candidates('unknown') == []
    r = CostAwareRanker({mid: i for i, mid in enumerate(m.movie_ids)}, 0)
    assert r.recommend(m, '1') == m.recommend('1')


def test_route_only_changes_known_treatment():
    class Base:
        def has_user(self, uid): return uid == '1'
        def recommend(self, uid, n=20): return ['expensive']
        def scored_candidates(self, uid, n=200): return [('expensive', 1), ('cheap', .9)]
    r = Recommender(Base(), cost_ranker=CostAwareRanker({'expensive': 100, 'cheap': 0}, 1))
    assert r.recommend('1', k=1, variant='cost_aware') == ['cheap']
    assert r.recommend('1', k=1, variant='control') == ['expensive']
    assert r.recommend('2', k=1, variant='cost_aware') == ['expensive']


def test_e2_fails_startup_without_cost_bundle(tmp_path):
    m = ContentBasedRecommender()
    cfg = ServingConfig(model_dir=str(tmp_path), experiment_name='e2',
                        experiment_variants='control:50,cost_aware:50', experiment_scope='known',
                        request_log_dir=str(tmp_path/'logs'), experiment_cost_lambda=.2)
    with pytest.raises(FileNotFoundError):
        create_app(Recommender(m), cfg)


def test_promote_bundles_costs_and_training_identity(data_dir):
    movies = data_dir/'raw'/'movies.jsonl'
    rows = [json.loads(x) for x in movies.read_text().splitlines() if x.strip()]
    for row in rows:
        row.get('data', row)['license_cost'] = 3.0
    movies.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    split.split(); fit, _, meta = split.load_split()
    _, _, trained = train.train('b', fit, meta, version='e2')
    bundle, md = promote.promote('b', version='e2', with_cold_start=False, with_profiles=False)
    from pathlib import Path
    assert json.loads((Path(bundle)/'costs.json').read_text())
    assert md['files']['costs.json']['sha256'] == promote.sha256(Path(bundle)/'costs.json')
    assert md['training_data'] == trained['training_data']
