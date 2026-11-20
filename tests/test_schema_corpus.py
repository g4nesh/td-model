import copy
import json
import pytest
from tdmodel.schema import validate_record, write_jsonl, read_jsonl, task_key, file_sha256
from tdmodel.corpus import assemble
from tdmodel.splits import make_split, validate_split


def record(i=0):
    return {"schema_version":1, "run_id":f"x:{i}", "group_id":f"g:{i}", "parent_run_id":None,
            "source":{"name":"x","url":"https://example.org/data","revision":"v1","artifact_sha256":"a"*64,"license":"CC-BY-4.0"},
            "experiment_type":"pretraining", "model":{"family":"tiny","parameter_count":100},
            "dataset":{"name":"text","version":"1","tokenizer":"byte"}, "recipe":{"learning_rate":.001*(i+1),"seed":i},
            "recipe_family":"adamw", "metric":{"name":"loss","split":"validation","direction":"min","unit":"nats"},
            "budget":{"axis":"steps","planned":3}, "curve":[{"step":1,"value":3.},{"step":2,"value":2.},{"step":3,"value":1.+i*.01}],
            "outcome":{"status":"completed","value":1.+i*.01}, "provenance":{"kind":"measured"},"metadata":{}}


@pytest.mark.parametrize("mutation", [lambda r:r['curve'].append({'step':2,'value':1}),lambda r:r['curve'][0].update(value=float('nan')),lambda r:r['metric'].update(direction='down'),lambda r:r['source'].update(artifact_sha256='unknown')])
def test_invalid_records_rejected(mutation):
    r=record();mutation(r)
    with pytest.raises(ValueError):validate_record(r)


def test_metric_identity_separates_tasks():
    a=record();b=copy.deepcopy(a);b['metric']['split']='train'
    assert task_key(a)!=task_key(b)
    b=copy.deepcopy(a);b['dataset']['tokenizer']='other'
    assert task_key(a)!=task_key(b)


def test_dedup_connects_alias_siblings_before_split(tmp_path):
    a=record();b=copy.deepcopy(a);b['run_id']='alias';b['group_id']='aliasgroup';b['source']['name']='mirror'
    c=record(1);c['source']['name']='mirror';c['group_id']='aliasgroup'
    p=tmp_path/'input.jsonl';write_jsonl(p,[a,b,c])
    result=assemble([p],tmp_path/'out')
    rows=list(read_jsonl(tmp_path/'out'/'records.jsonl'))
    assert result['records']==2 and result['duplicates_removed']==1
    assert rows[0]['group_id']==rows[1]['group_id']


def test_seed_replicates_stay_together_and_splits_reproducible(tmp_path):
    rows=[record(i) for i in range(20)]
    duplicate=copy.deepcopy(rows[0]);duplicate['run_id']='replicate';duplicate['group_id']='other';duplicate['recipe']['seed']=999;duplicate['curve'][-1]['value']=1.2;duplicate['outcome']['value']=1.2
    p=tmp_path/'input.jsonl';write_jsonl(p,rows+[duplicate]);assemble([p],tmp_path/'out')
    p=tmp_path/'out'/'records.jsonl'
    a=make_split(p,tmp_path/'a.json');b=make_split(p,tmp_path/'b.json')
    assert a==b and a['assignments']['x:0']==a['assignments']['replicate']
    assert set(a['counts'])=={'train','validation','test'}
    a['corpus_sha256']='wrong'
    with pytest.raises(ValueError,match='hash'):validate_split(p,a)


def test_assemble_refuses_overwrite_and_id_conflicts(tmp_path):
    p=tmp_path/'input.jsonl';write_jsonl(p,[record()]);assemble([p],tmp_path/'out')
    with pytest.raises(FileExistsError):assemble([p],tmp_path/'out')
    other=record();other['curve'][-1]['value']=50
    write_jsonl(p,[record(),other])
    with pytest.raises(ValueError,match='Conflicting'):assemble([p],tmp_path/'conflict')


def test_scale_holdout_whole_groups(tmp_path):
    rows=[record(i) for i in range(12)]
    for i,r in enumerate(rows):r['model']['parameter_count']=100 if i<8 else 200
    p=tmp_path/'input.jsonl';write_jsonl(p,rows);assemble([p],tmp_path/'out');p=tmp_path/'out'/'records.jsonl'
    split=make_split(p,tmp_path/'split.json',holdout_field='model.parameter_count',minimum_test_value=150)
    assert all(split['assignments'][f'x:{i}']=='test' for i in range(8,12))
    assert all(split['assignments'][f'x:{i}']!='test' for i in range(8))
