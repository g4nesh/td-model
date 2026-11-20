import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from tdmodel.poc_evaluation import _observable
from tdmodel.baselines import feature_row
from tdmodel.schema import read_jsonl
root=Path('runs/gpu-poc-20261120')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
frozen=json.loads((root/'evaluation/frozen_predictions.json').read_text())
report=json.loads((root/'evaluation/report.json').read_text())
summary=json.loads((root/'collection-summary.json').read_text())
assert sha(root/'evaluation/frozen_predictions.json')==report['frozen_predictions_sha256']
assert sha(root/'records.jsonl')==frozen['corpus_sha256']==summary['records_sha256']
assert sha(root/'split.json')==frozen['split_sha256']
for name,digest in frozen['protocol']['implementation_sha256'].items():
    assert sha(Path('tdmodel')/name)==digest,name
rows={r['run_id']:r for r in read_jsonl(root/'records.jsonl')}
assert len(rows)==288
assert all(r['outcome']['status']=='completed' for r in rows.values())
result={'status':'passed','records_verified':len(rows),'frozen_predictions_sha256':sha(root/'evaluation/frozen_predictions.json'),'training_implementation_matches_local':True,'models':{}}
for name,metadata in frozen['models'].items():
    path=root/'evaluation'/f'{name}.joblib'
    assert sha(path)==metadata['sha256']
    saved=joblib.load(path)
    expected=frozen['test_predictions'][name]
    ids=sorted(expected)
    features=[feature_row(_observable(rows[i]),target_step=1000,feature_set=saved['feature_set']) for i in ids]
    with threadpool_limits(limits=1):
        actual=saved['pipeline'].predict(features)
    target=np.array([expected[i] for i in ids])
    assert np.allclose(actual,target,rtol=1e-12,atol=1e-12),name
    result['models'][name]={'test_predictions_checked':len(ids),'max_absolute_difference':float(np.max(np.abs(actual-target))),'sha256':sha(path)}
Path('reports/gpu-2026-11-20/local-inference-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
