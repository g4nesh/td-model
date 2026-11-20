"""Preserve the completed GPU workspace with nonconflicting Mac input paths."""
import importlib.util
import json
import os
from pathlib import Path

source = Path('/workspace/td-model-20261120')
staging = Path('/workspace/td-model-transfer-20261120')
output = Path('/workspace/td-model-transfer-20261120-parts')
report = source / 'reports/gpu-2026-11-20'
assert (report / 'session.exit').exists(), 'Do not archive a running study'
progress = json.loads((report / 'progress.json').read_text())
assert progress['session_exit'] is not None, 'Wait for the final monitor receipt'
assert not staging.exists() and not output.exists(), 'Preserve earlier attempts'
staging.mkdir()
mappings = {
    'data/gpu-poc-text': 'data/gpu-poc-text-20261120',
    'runs/gpu-poc-20261120': 'runs/gpu-poc-20261120',
    'reports/gpu-2026-11-20': 'runs/gpu-poc-20261120/execution-reports',
}
for src, dst in mappings.items():
    for p in sorted((source / src).rglob('*')):
        assert not p.is_symlink(), p
        if p.is_file():
            target = staging / dst / p.relative_to(source / src)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, target)
transfer = {
    'source': str(source), 'path_mapping': mappings,
    'training_source_commit': '7309f3b',
    'note': 'Input files were placed under a distinct local directory to preserve the historical data manifest. Original recorded absolute paths, hashes, and timestamps are unchanged.',
    'session_exit': progress['session_exit'],
}
(staging / 'runs/gpu-poc-20261120/transfer.json').write_text(json.dumps(transfer, indent=2)+'\n')
spec = importlib.util.spec_from_file_location('archive', source / 'scripts/experiment_archive.py')
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)
snapshot = archive.pack(staging, output, 'gpu-transfer-20261120')
print(json.dumps({k: snapshot[k] for k in ['tag', 'file_count', 'uncompressed_bytes', 'archive_bytes', 'archive_sha256']}, indent=2))
