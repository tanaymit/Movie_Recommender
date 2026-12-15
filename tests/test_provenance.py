import json
import pytest
from pipeline.provenance import fingerprint, training_identity, lookup


def test_fingerprint_records_content_time_and_mutations(tmp_path):
    p = tmp_path/'ratings.csv'
    p.write_text('timestamp,user_id\n2026-01-02,1\n2026-01-01,2\n')
    a = fingerprint(p)
    assert a['rows'] == 2 and a['min_event_time'] == '2026-01-01'
    p.write_text(p.read_text()+'2026-01-03,3\n')
    assert fingerprint(p)['sha256'] != a['sha256']


def test_actual_training_records_have_independent_hashes(tmp_path):
    fit = {'ratings': [('1','a',8)], 'watches': []}
    a = training_identity(fit, {}, tmp_path)
    fit['ratings'][0] = ('1','a',9)
    b = training_identity(fit, {}, tmp_path)
    assert a['processed_inputs']['ratings']['sha256'] != b['processed_inputs']['ratings']['sha256']
    assert not a['raw_files']['ratings.csv']['available']


def test_lookup_and_legacy_gap(tmp_path):
    logs=tmp_path/'logs'; logs.mkdir()
    models=tmp_path/'models'; (models/'v1').mkdir(parents=True)
    row={'request_id':'abc', 'user_id':'1', 'ts':'2026-01-01T00:00:00Z', 'model_version':'v1'}
    (logs/'requests.jsonl').write_text(json.dumps(row)+'\n')
    md={'model':{'git_commit':'123', 'git_dirty':False}, 'files':{}}
    path=models/'v1'/'metadata.json'; path.write_text(json.dumps(md))
    assert not lookup(logs, models, request_id='abc')['complete']
    md['training_data']={'processed_inputs':{'ratings':{'sha256':'abc'}}}
    path.write_text(json.dumps(md))
    assert lookup(logs, models, user_id='1', at=row['ts'])['complete']
    with pytest.raises(ValueError): lookup(logs, models, request_id='missing')
    row['model_version']='../escape'; (logs/'requests.jsonl').write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError): lookup(logs, models, request_id='abc')
