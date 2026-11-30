import json
import tempfile
import unittest
from pathlib import Path

from build_lm_corpus import build_lm_corpus


class LanguageModelCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(
            dir="/tmp",
            prefix="lm-corpus-test-",
        )
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.text_dir = self.root / "texts"
        self.text_dir.mkdir()
        self.corrections_path = self.root / "corrections.json"
        self.enrichment_path = self.root / "enrichment.json"

    def write_json(self, path, value):
        path.write_text(
            json.dumps(value, ensure_ascii=False),
            encoding="utf-8",
        )

    def test_collects_sources_normalizes_and_deduplicates(self):
        (self.text_dir / "a.txt").write_text(
            "أحلى حلوة!\n\n",
            encoding="utf-8",
        )
        nested = self.text_dir / "nested"
        nested.mkdir()
        (nested / "b.TXT").write_text(
            "احلي حلوه\n",
            encoding="utf-8",
        )
        self.write_json(
            self.corrections_path,
            {
                "version": 1,
                "corrections": [
                    {
                        "video": "1.mp4",
                        "segment_id": "seg_001",
                        "find": "wrong words",
                        "replace": "أحلى حلوة",
                    },
                ],
            },
        )
        self.write_json(
            self.enrichment_path,
            {
                "version": 1,
                "segments": [
                    {
                        "segment_id": "seg_001",
                        "caption": {
                            "text": "احلي حلوه",
                            "status": "approved",
                        },
                    },
                    {
                        "segment_id": "seg_002",
                        "caption": {
                            "text": "نص غير معتمد",
                            "status": "pending",
                        },
                    },
                ],
            },
        )

        corpus = build_lm_corpus(
            [self.text_dir],
            self.corrections_path,
            self.enrichment_path,
        )

        self.assertEqual(corpus["normalizer"], "analyze.normalize_words")
        self.assertEqual(corpus["summary"]["unique_sentences"], 1)
        sentence = corpus["sentences"][0]
        self.assertEqual(sentence["text"], "احلي حلوه")
        self.assertEqual(len(sentence["sources"]), 4)
        self.assertTrue(
            all("wrong words" not in source for source in sentence["sources"])
        )

    def test_does_not_include_pending_or_rejected_captions(self):
        self.write_json(
            self.corrections_path,
            {"version": 1, "corrections": []},
        )
        self.write_json(
            self.enrichment_path,
            {
                "version": 1,
                "segments": [
                    {
                        "segment_id": "seg_pending",
                        "caption": {"text": "معلق", "status": "pending"},
                    },
                    {
                        "segment_id": "seg_rejected",
                        "caption": {"text": "مرفوض", "status": "rejected"},
                    },
                ],
            },
        )

        corpus = build_lm_corpus(
            [],
            self.corrections_path,
            self.enrichment_path,
        )

        self.assertEqual(corpus["sentences"], [])
        self.assertEqual(corpus["summary"]["approved_captions"], 0)

    def test_missing_text_directory_is_an_error(self):
        self.write_json(
            self.corrections_path,
            {"version": 1, "corrections": []},
        )
        self.write_json(
            self.enrichment_path,
            {"version": 1, "segments": []},
        )

        with self.assertRaisesRegex(ValueError, "text input directory"):
            build_lm_corpus(
                [self.root / "missing"],
                self.corrections_path,
                self.enrichment_path,
            )


if __name__ == "__main__":
    unittest.main()
