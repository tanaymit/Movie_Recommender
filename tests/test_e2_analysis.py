import json
from collections import Counter
import pytest
from pipeline.e2_analysis import analyse, compare_clusters


def test_versions_and_windows_use_exact_exposure(tmp_path):
    rows=[]
    for uid, arm in [('1','control'), ('2','cost_aware')]:
        for i,(time,ver,movie) in enumerate([('10:00:00','v1','a'),('10:10:00','v2','b')]):
            rows.append(dict(request_id=uid+str(i),user_id=uid,ts='2026-11-16T'+time+'Z',
                             model_version=ver,variant=arm,experiment='e2_cost_aware',recs=[movie]))
    log=tmp_path/'requests.jsonl'; log.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    events=[]
    for uid in ('1','2'):
        events += [f'2026-11-16T10:15:00,{uid},GET /data/m/a/1.mpg',
                   f'2026-11-16T10:20:00,{uid},GET /data/m/b/1.mpg',
                   f'2026-11-16T10:21:00,{uid},GET /rate/b=8']
    snap=tmp_path/'events.log'; snap.write_text('\n'.join(events))
    movies=tmp_path/'movies.jsonl'; movies.write_text(json.dumps({'id':'b','license_cost':2})+'\n')
    r=analyse(str(log),[str(snap)],'2026-11-16T10:00:00Z','2026-11-16T11:00:00Z',
              '2026-11-16T12:00:00Z',str(movies),samples=30)
    assert r['strata']['v1']['hit_at_20']['control']['value']==0
    assert r['strata']['v2']['hit_at_20']['control']['value']==1
    assert r['strata']['pooled']['license_cost_per_play']['control']['value']==2
    assert r['strata']['pooled']['counts']['control']['ratings']==1
    with pytest.raises(ValueError):
        analyse(str(log),[str(snap)],'2026-11-16T10:00:00Z','2026-11-16T11:00:00Z',
                '2026-11-16T11:30:00Z',str(movies))


def test_cluster_cost_ratio_counts_zero_outcome_users():
    groups={a:{str(i):Counter(cost_sum=c,plays=1) for i in range(20)}
            for a,c in [('control',4),('cost_aware',2)]}
    groups['control']['none']=Counter(cost_sum=0,plays=0)
    r=compare_clusters(groups,'cost_sum','plays',samples=30)
    assert r['control']['users']==21
    assert r['difference']==-2
    assert r['ci95']==[-2,-2]
