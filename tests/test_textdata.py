from pathlib import Path
import tempfile
import unittest

from tdmodel.textdata import render_split, overlap_audit, prepare_wikitext, SPLITS


class TextDataTests(unittest.TestCase):
    def test_preserves_headings_unicode_and_empty_rows(self):
        rows = ["", " = Article α = \n", "", " A café paragraph.\n", " = = Section = = \n", "last"]
        data, stats, docs = render_split(rows)
        self.assertEqual(data.decode(), "\n = Article α = \n\n A café paragraph.\n = = Section = = \nlast\n")
        self.assertEqual(stats["added_row_separator_bytes"], 3)
        self.assertEqual(len(docs), 1)
        self.assertEqual(data[docs[0]["start_byte"]:docs[0]["end_byte"]].decode().splitlines()[0], " = Article α = ")

    def test_invalid_or_empty_rows_fail(self):
        for rows in ([], ["", "\n"], [None]):
            with self.assertRaises(ValueError):
                render_split(rows)

    def test_audit_reports_shared_passages_and_rejects_identical_splits(self):
        common = "A" * 100 + "\n"
        texts, docs = {}, {}
        for split in SPLITS:
            texts[split], _, docs[split] = render_split([f" = {split} = \n", common])
        audit = overlap_audit(texts, docs)
        self.assertEqual(audit["pairs"]["train__validation"]["shared_distinct_lines_at_least_80_bytes"], 1)
        self.assertEqual(audit["pairs"]["train__validation"]["identical_detected_documents"], 0)
        texts["validation"] = texts["train"]
        with self.assertRaises(ValueError):
            overlap_audit(texts, docs)

    def test_existing_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                prepare_wikitext(Path(directory))


if __name__ == "__main__":
    unittest.main()
