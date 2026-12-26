import json

import pytest

from scripts.trajectory_plan import panel, profiles
from tdmodel.trajectory_panel import match_histories, verify_record
from tdmodel import trajectory_collect as collect


def test_paired_design_and_independent_budgets():
    rows = panel()
    assert len(rows) == 192
    assert len({x['seed'] for x in rows}) == 96
    assert len({(x['lr'], x['wd']) for x in rows}) == 24
    assert len({x['seed'] for x in profiles()} & {x['seed'] for x in rows}) == 0
    twins = [dict(r, prefix=[1], state={'grad': 1}) for r in rows]
    assert match_histories(twins) == 96
    with pytest.raises(ValueError, match="Missing twin"):
        match_histories(twins[:-1])
    twins[0]['state']['grad'] = 0
    with pytest.raises(ValueError, match="state changed"):
        match_histories(twins)


def test_receipts_reject_future_cutoff_and_wrong_checkpoint(tmp_path):
    binding = panel()[0]
    rid = binding['run_id']
    collect.write_json(tmp_path / f'{rid}.attempt.json', dict(binding, status='started', plan_sha256='a'))
    before, after = collect.observation_steps(binding['steps'])
    row = dict(binding, status='completed', plan_sha256='a', config=collect.config_for(binding, 'cuda'),
               data={k: {'sha256': v} for k, v in collect.TEXT_SHA256.items()},
               prefix_steps=before, future_steps=after, prefix=before, future=after, cutoff_step=before[-1],
               source_sha256={k: collect.file_sha(collect.Path(collect.__file__).with_name(k))
                              for k in ('trajectory_collect.py', 'branching.py')},
               verification={'requested': False, 'cutoff_feature_logging_state_unchanged': True}, checkpoints={})
    for name in ('cutoff', 'final'):
        path = tmp_path / f'{rid}.{name}.pt'
        path.write_bytes(b'mock')
        row['checkpoints'][name] = dict(file=path.name, sha256=collect.file_sha(path))
    record = tmp_path / f'{rid}.json'
    record.write_text(json.dumps(row))
    assert verify_record(tmp_path, binding, 'a', False) == row
    record.write_text(json.dumps(dict(row, cutoff_step=before[-1]+1)))
    with pytest.raises(ValueError, match='Wrong grid'):
        verify_record(tmp_path, binding, 'a', False)
    record.write_text(json.dumps(row))
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Wrong checkpoint'):
        verify_record(tmp_path, binding, 'a', False)
