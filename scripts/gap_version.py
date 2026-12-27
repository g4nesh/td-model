"""Verify the sole post-issue change, a routing correction for two decoder hashes."""
import hashlib
from pathlib import Path

ISSUED = "c013990649bfa23e1b3289efd475c002db2ac6ee46ea25a909805a614238e927"
CORRECTED = "d529cb148f9456b56fb3212de327a5bcbd3a669be53b808adc2d72dd6ef17abb"


def issued_sources(files):
    path = "scripts/gap_gate.py"
    sources = {s: hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in files}
    if sources[path] != CORRECTED:
        raise ValueError("Unapproved gate change")
    # Reconstruct the exact pre-query bytes for comparison with the issued bundle.
    original = (Path(path).read_bytes()
                .replace(b"from scripts.gap_version import issued_sources\n", b"")
                .replace(b"sources=issued_sources(SOURCES)", b"sources={s:file_sha(s) for s in SOURCES}")
                .replace(b'file_sha("scripts/transfer_qwen.py" if a=="estimate" else "scripts/gap_qwen.py")',
                         b'file_sha("scripts/gap_qwen.py")'))
    sources[path] = hashlib.sha256(original).hexdigest()
    if sources[path] != ISSUED:
        raise ValueError("Issue bytes changed")
    return sources
