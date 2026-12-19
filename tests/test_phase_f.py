import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from datascout.chunking import chunk_markdown
from datascout.cleaning import clean_filing
from datascout.embeddings import HashEmbedder
from datascout.ingest import ingest
from datascout.passages import audit, evaluate_passages
from datascout.retrieval import Retriever
from datascout.store import Store


class PhaseF(unittest.TestCase):

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        self.root = Path(tmp.name)
        self.store = Store(self.root / "test.db")
        self.emb = HashEmbedder()

        self.doc = self.root / "sample.md"

        self.anchor = (
            "supplier shortages and production delays"
        )

        self.doc.write_text(
            "# Risks\n24\n\nTable of Contents\n\n"
            + self.anchor
        )

        self.doc.with_name(
            "sample.md.meta.json"
        ).write_text(
            json.dumps({
                "ticker": "NVDA",
                "item": "1A"
            })
        )

        self.row = {
            "id": "one",
            "split": "dev",
            "question": "supplier shortages",
            "doc_id": "sample.md",
            "anchor": self.anchor
        }

        self.engine = Retriever(
            self.store,
            self.emb
        )

    def test_long_paragraph(self):

        body = " ".join(
            f"token{i}" for i in range(600)
        )

        parts = chunk_markdown(body)

        self.assertGreater(len(parts), 2)

        self.assertTrue(
            all(
                p.text in body and len(p.text) <= 900
                for p in parts
            )
        )

        self.assertEqual(
            set(body.split()),
            set(" ".join(p.text for p in parts).split())
        )

    def test_preserve_numbers(self):

        text = "2025\n33\nRead the table of contents."

        self.assertEqual(
            clean_filing(text),
            text
        )

    def test_index(self):

        self.assertEqual(
            ingest(
                self.store,
                self.emb,
                self.root
            ).added,
            ["sample.md"]
        )

        self.assertNotIn(
            "24",
            self.store.get_document("sample.md")["body"]
        )

        self.assertEqual(
            ingest(
                self.store,
                self.emb,
                self.root
            ).chunks_embedded,
            0
        )

        with patch(
            "datascout.cleaning.__file__",
            str(self.doc)
        ):
            self.assertEqual(
                ingest(
                    self.store,
                    self.emb,
                    self.root
                ).updated,
                ["sample.md"]
            )

    def test_duplicates(self):

        self.doc.write_text(self.anchor)

        (self.root / "other.md").write_text(
            self.anchor
        )

        ingest(self.store, self.emb, self.root)

        self.assertEqual(
            len(audit(self.store)["exact_duplicate_groups"]),
            1
        )

    def test_passage(self):

        ingest(self.store, self.emb, self.root)

        result = evaluate_passages(
            self.engine,
            [self.row]
        )

        self.assertEqual(
            result["modes"]["bm25"]["summary"]["hit@1"],
            1
        )

        for edit in [
            {"split": "test"},
            {"anchor": "a passage which does not occur here"}
        ]:
            with self.assertRaises(ValueError):
                evaluate_passages(
                    self.engine,
                    [self.row | edit]
                )

    def test_wrong_passage(self):

        self.doc.write_text(
            self.anchor + "\n\n## Other\ncybersecurity"
        )

        ingest(self.store, self.emb, self.root)

        result = evaluate_passages(
            self.engine,
            [self.row | {"question": "cybersecurity"}]
        )

        self.assertEqual(
            result["modes"]["bm25"]["cases"][0]["error"],
            "wrong_passage"
        )