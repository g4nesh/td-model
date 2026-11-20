"""Reproducible small real-text corpus for controlled byte-LM experiments.

Uses the publisher's WikiText-2 raw splits without moving documents, filtering
headings, normalizing whitespace, or generating text. Raw artifacts and their
immutable source hashes are retained for independent inspection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from .ingest_ncpl import download

REPO = "Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CONFIG = "wikitext-2-raw-v1"
SPLITS = ("train", "validation", "test")
# These content hashes are the LFS SHA256 identifiers in the pinned repository.
ARTIFACT_HASHES = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
EXPECTED_ROWS = {"train": 36718, "validation": 3760, "test": 4358}
PUBLISHER_PAGE = "https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset/"
TITLE = re.compile(r"^\s*=\s+([^=\n].*?)\s+=\s*$")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render_split(rows: list[str]) -> tuple[bytes, dict, list[dict]]:
    """Retain every source character, adding only missing row-ending newlines.

Empty Parquet text rows represent blank lines. Concatenating them as empty
strings would delete those lines; we explicitly restore their row separator.
"""
    chunks, starts = [], []
    offset = 0
    added = 0
    for index, text in enumerate(rows):
        if not isinstance(text, str):
            raise ValueError(f"Non-string text at row {index}")
        match = TITLE.fullmatch(text.strip())
        if match:
            starts.append((offset, match[1].strip()))
        if not text.endswith("\n"):
            text += "\n"
            added += 1
        chunk = text.encode("utf-8", errors="strict")
        chunks.append(chunk)
        offset += len(chunk)
    data = b"".join(chunks)
    if not data.strip():
        raise ValueError("Empty corpus split")
    documents = []
    for i, (start, title) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(data)
        documents.append({"title": title, "start_byte": start, "end_byte": end,
                          "sha256": sha256(data[start:end]), "bytes": end - start})
    stats = {"rows": len(rows), "source_characters": sum(len(s) for s in rows),
             "source_utf8_bytes": sum(len(s.encode("utf-8")) for s in rows),
             "empty_source_rows": sum(s == "" for s in rows),
             "added_row_separator_bytes": added, "bytes": len(data),
             "characters": len(data.decode("utf-8")), "sha256": sha256(data),
             "detected_documents": len(documents),
             "preamble_bytes": starts[0][0] if starts else len(data)}
    return data, stats, documents


def overlap_audit(payloads: dict[str, bytes], documents: dict[str, list[dict]]) -> dict:
    if set(payloads) != set(SPLITS) or set(documents) != set(SPLITS):
        raise ValueError("Need distinct train/validation/test inputs")
    if len({sha256(payloads[name]) for name in SPLITS}) != 3:
        raise ValueError("Train/validation/test splits have identical content")
    pairs = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            titles_a = {d["title"].casefold() for d in documents[a]}
            titles_b = {d["title"].casefold() for d in documents[b]}
            docs_a = {d["sha256"] for d in documents[a]}
            docs_b = {d["sha256"] for d in documents[b]}
            lines_a = {line.strip() for line in payloads[a].splitlines() if len(line.strip()) >= 80}
            lines_b = {line.strip() for line in payloads[b].splitlines() if len(line.strip()) >= 80}
            shared = lines_a & lines_b
            pairs[a + "__" + b] = {
                "shared_document_titles_casefolded": sorted(titles_a & titles_b),
                "identical_detected_documents": len(docs_a & docs_b),
                "shared_distinct_lines_at_least_80_bytes": len(shared),
                "shared_distinct_line_bytes": sum(map(len, shared)),
                "distinct_long_lines": {a: len(lines_a), b: len(lines_b)},
            }
    return {"split_content_hashes_distinct": True, "pairs": pairs,
            "method": "Publisher splits retained; top-level '=' headings mark approximate article boundaries; exact document hashes and stripped lines >=80 UTF-8 bytes compared.",
            "limitations": "Exact matching does not establish absence of paraphrase, partial passage overlap, or benchmark contamination. Heading parsing is a documented heuristic, not authoritative document IDs."}


def prepare_wikitext(output_dir: Path) -> dict:
    """Fetch the pinned official Parquet artifacts and produce UTF-8 text."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing data directory: {output_dir}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("WikiText preparation requires optional dependency pyarrow") from exc
    output_dir.mkdir(parents=True)
    artifacts, payloads, documents, split_stats = [], {}, {}, {}
    for split in SPLITS:
        filename = f"{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{CONFIG}/{filename}"
        path = output_dir / "raw" / filename
        artifact = download(url, path, max_bytes=16 * 1024 * 1024)
        if artifact["sha256"] != ARTIFACT_HASHES[split]:
            raise ValueError(f"Source hash mismatch for {split}; do not use partial output")
        artifact["expected_sha256"] = ARTIFACT_HASHES[split]
        artifact["verified"] = True
        artifacts.append(artifact)
        table = pq.read_table(path)
        if table.column_names != ["text"] or table.num_rows != EXPECTED_ROWS[split]:
            raise ValueError(f"Unexpected source schema/row count for {split}")
        payloads[split], split_stats[split], documents[split] = render_split(table.column("text").to_pylist())
    audit = overlap_audit(payloads, documents)
    for split in SPLITS:
        path = output_dir / (split + ".txt")
        with path.open("xb") as stream:
            stream.write(payloads[split])
        split_stats[split]["path"] = str(path)
    card_url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/README.md"
    card_artifact = download(card_url, output_dir / "SOURCE_DATASET_CARD.md", max_bytes=256 * 1024)
    attribution = (
        "WikiText-2 raw v1, Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher (2016).\n"
        "Source: Salesforce/wikitext, Wikipedia contributors.\n"
        f"Publisher announcement: {PUBLISHER_PAGE}\n"
        "Paper: https://arxiv.org/abs/1609.07843\n"
        "Publisher links CC BY-SA 3.0: https://creativecommons.org/licenses/by-sa/3.0/\n"
        "Pinned Hugging Face card metadata lists CC BY-SA 3.0 and GFDL; its prose says CC BY-SA 4.0.\n"
        "This discrepancy is retained rather than silently resolved. See SOURCE_DATASET_CARD.md.\n"
        "Modification: UTF-8 serialization of ordered text rows, adding a newline only where a row lacks one.\n"
        "All content, headings and source split assignments are preserved; no training data were generated.\n"
    )
    (output_dir / "ATTRIBUTION.txt").write_text(attribution, encoding="utf-8")
    manifest = {
        "schema_version": 1, "name": "WikiText-2 raw v1", "source_repo": REPO,
        "revision": REVISION, "config": CONFIG, "collected_at": datetime.now(timezone.utc).isoformat(),
        "publisher_url": PUBLISHER_PAGE, "source_artifacts": artifacts, "dataset_card": card_artifact,
        "license": "CC-BY-SA-3.0 (publisher link); HF card also lists GFDL and inconsistent 4.0 prose",
        "license_evidence": {"publisher_link": "https://en.wikipedia.org/wiki/Wikipedia:Text_of_Creative_Commons_Attribution-ShareAlike_3.0_Unported_License",
                             "hf_metadata": ["cc-by-sa-3.0", "gfdl"], "hf_prose": "CC BY-SA 4.0"},
        "splits": split_stats, "overlap_audit": audit,
        "transformation": "Preserve every source character in source row order, encode UTF-8, append LF only to rows without a terminal LF. Preserve publisher splits; no heading removal, deduplication, normalization or synthetic text.",
        "provenance_kind": "measured_source_text", "tokenizer": "raw_utf8_bytes_0_to_255",
        "intended_use": "Small controlled language-model training pilot; test split reserved for final evaluation.",
        "limitations": ["Small, older English Wikipedia corpus; not evidence of modern LLM or cross-domain transfer.",
                        "Raw variant is raw relative to unknown-token replacement, not a pristine Wikipedia dump.",
                        "Concatenated byte stream can span article boundaries; document byte offsets are supplied.",
                        "Exact overlap audit is not a proof of complete content independence."]}
    for filename, obj in (("documents.json", documents), ("manifest.json", manifest)):
        with (output_dir / filename).open("x", encoding="utf-8") as stream:
            json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare_wikitext(args.output)
    print(json.dumps({"output": str(args.output), "revision": REVISION, "splits": manifest["splits"],
                      "overlap_audit": manifest["overlap_audit"]}, indent=2))


if __name__ == "__main__":
    main()
