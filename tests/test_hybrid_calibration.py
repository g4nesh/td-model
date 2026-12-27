import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts import hybrid_calibration as hc
from scripts import hybrid_results as shared


@pytest.fixture
def fixture(tmp_path):
    root=tmp_path/'source';(root/'targets').mkdir(parents=True)
    methods=list(hc.BASE_METHODS)+['recipe_800']
    plan={'methods':methods,'targets':[]};predictions=[]
    for ai,architecture in enumerate(shared.ARCHITECTURES):
        for i,rate in enumerate(shared.RATES):
            for schedule in ('flat','cosine'):
                for rep in range(2):
                    rid=f'{architecture}-{i}-{schedule}-{rep}'
                    metadata=dict(run_id=rid,architecture=architecture,cell=architecture,steps=1600,
                                  lr=rate,wd=.075,seed=100+10*i+rep,schedule=schedule)
                    plan['targets'].append(metadata)
                    level=3.5+.2*np.log(rate/shared.RATES[0])+.1*ai+.07*(schedule=='cosine')+.002*rep
                    loss=[float(level-.04*k) for k in range(21)]
                    (root/'targets'/f'{rid}.json').write_text(json.dumps(dict(metadata,status='completed',loss=loss,elapsed_s=10.)))
                    for mi,method in enumerate(methods):
                        bias=.05+.01*mi+.03*np.log(rate/shared.RATES[0])
                        predictions.append(dict(run_id=rid,method=method,cutoff=320,prediction=[v+bias for v in loss[5:]]))
    (root/'plan.json').write_text(json.dumps(plan))
    (root/'predictions.jsonl').write_text('\n'.join(json.dumps(p) for p in predictions)+'\n')
    return root,tmp_path/'calibration',plan,predictions


def test_extreme_donors_only_and_exact_log_residuals(fixture):
    root,_,plan,_=fixture
    summary,records=hc.evaluate(root)
    assert len(records)==48*19
    assert not {r['run_id'] for r in records}&set(summary['provenance']['donor_target_sha256'])
    assert len(summary['provenance']['donor_target_sha256'])==24
    assert len(summary['provenance']['evaluation_target_sha256'])==48
    for method in hc.BASE_METHODS:
        score=summary['methods_by_scope']['all'][f'cal_loglr__{method}']['all']
        assert score['trajectory_mae']<1e-14
        assert score['relative_perplexity_5pct']['trajectory_count']==48
    assert summary['methods_by_scope']['unseen']['hybrid_primary']['all']['runs']==32
    assert summary['methods_by_scope']['gru']['hybrid_primary']['all']['runs']==16
    assert summary['donor_cost']['total_completed_donor_steps']==38400
    assert summary['donor_cost']['sum_run_elapsed_seconds']==240.
    assert summary['donor_cost']['donor_steps_beyond_original_320_prefixes']==30720
    np.testing.assert_allclose(summary['methods_by_scope']['all']['cal_donor_gain_loglr']['all']['trajectory_mae'],0.,atol=1e-14)


def test_donor_fit_precedes_interior_file_access(fixture):
    root,_,plan,_=fixture
    donor_rates={shared.RATES[i] for i in hc.DONOR_INDICES}
    interior={root/'targets'/f"{r['run_id']}.json" for r in plan['targets'] if r['lr'] not in donor_rates}
    real_read=Path.read_bytes;real_fit=hc.fit_donors;done=False
    def guarded(path):
        if path in interior:assert done,'Interior outcomes opened before donor fit'
        return real_read(path)
    def checked_fit(rows,supplied):
        nonlocal done
        assert all(r['lr'] in donor_rates for r in rows)
        model=real_fit(rows,supplied);done=True;return model
    with patch.object(Path,'read_bytes',guarded),patch.object(hc,'fit_donors',checked_fit):
        hc.evaluate(root)
    assert done


def test_interior_future_cannot_change_calibration_or_predictions(fixture):
    root,_,plan,_=fixture
    before,predictions=hc.evaluate(root)
    for r in plan['targets']:
        if r['lr'] in [shared.RATES[i] for i in hc.EVALUATION_INDICES]:
            path=root/'targets'/f"{r['run_id']}.json";row=json.loads(path.read_text())
            row['loss'][5:]=[x+2 for x in row['loss'][5:]];path.write_text(json.dumps(row))
    after,repeated=hc.evaluate(root)
    assert before['parameters']==after['parameters']
    assert predictions==repeated
    assert before['methods_by_scope']!=after['methods_by_scope']


def test_raw_control_preservation_scope_isolation_and_visible_boundary(fixture):
    root,_,_,_=fixture
    plan,bindings,supplied,_=shared.load_contract(root)
    donors,_=shared.read_targets(root,[r for r in bindings if r['lr'] in (shared.RATES[0],shared.RATES[-1])])
    model=hc.fit_donors(donors,supplied)
    binding=next(r for r in bindings if r['architecture']=='gru' and r['lr']==shared.RATES[1] and r['schedule']=='flat')
    row=json.loads((root/'targets'/f"{binding['run_id']}.json").read_text())
    visible={k:(row[k][:5] if k=='loss' else row[k]) for k in hc.VISIBLE}
    original={m:supplied[row['run_id'],m].tolist() for m in hc.BASE_METHODS}
    first=hc.predict_calibration(model,visible,original)
    for m in hc.BASE_METHODS:assert first[m]==original[m]
    with pytest.raises(ValueError,match='Unexpected visible'):
        hc.predict_calibration(model,{**visible,'future':row['loss'][5:]},original)
    changed=copy.deepcopy(donors)
    for r in changed:
        if r['architecture']!='gru' or r['schedule']!='flat':r['loss']=[x+10 for x in r['loss']]
    assert first==hc.predict_calibration(hc.fit_donors(changed,supplied),visible,original)
    assert first==hc.predict_calibration(json.loads(json.dumps(model)),visible,original)


def test_fresh_artifacts_prediction_hash_and_no_source_changes(fixture):
    root,dest,_,_=fixture
    source={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    result=hc.run(root,dest)
    assert result['methods']==19
    raw=(dest/'calibration-predictions.jsonl').read_bytes()
    summary=json.loads((dest/'calibration.json').read_text())
    assert shared.digest(raw)==summary['provenance']['calibration_predictions_sha256']
    assert len(raw.splitlines())==912
    assert source=={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='fresh'):hc.run(root,dest)


def test_reject_missing_donors_and_fixed_groups(fixture):
    root,_,plan,_=fixture
    victim=next(r for r in plan['targets'] if r['lr']==shared.RATES[0])
    (root/'targets'/f"{victim['run_id']}.json").unlink()
    with pytest.raises(ValueError,match='Incomplete'):hc.evaluate(root)
    with pytest.raises(ValueError,match='four held-out'):hc.paired([1.,2.,3.])
    assert hc.paired([0.,0.,0.,0.])['descriptive_95_interval']==[0.,0.]
