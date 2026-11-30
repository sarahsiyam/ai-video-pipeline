import json
import tempfile
import unittest
from pathlib import Path

from language_model import build_model, score_text


class LanguageModelTests(unittest.TestCase):
    def test_prefers_familiar_word_order_and_returns_finite_scores(self):
        model = build_model(
            {
                "version": 1,
                "sentences": [
                    {"text": "انا بحب الشاي"},
                    {"text": "انا بحب الشاي"},
                    {"text": "انا بحب القهوة"},
                ],
            }
        )

        expected = score_text("انا بحب الشاي", model)
        scrambled = score_text("الشاي بحب انا", model)
        unseen = score_text("جملة جديدة بالكامل", model)

        self.assertGreater(expected, scrambled)
        self.assertTrue(-float("inf") < unseen < 0)

    def test_deduplicates_sentences_and_keeps_unknown_word_support(self):
        model = build_model(
            {
                "version": 1,
                "sentences": [
                    {"text": "أحلى يوم"},
                    {"text": "احلي يوم"},
                ],
            }
        )

        self.assertEqual(model["sentence_count"], 1)
        self.assertEqual(
            score_text("كلمة غير موجودة", model),
            score_text("كلمة غير موجودة", model),
        )

    def test_rejects_empty_or_invalid_corpora(self):
        with self.assertRaisesRegex(ValueError, "no non-empty sentences"):
            build_model({"version": 1, "sentences": []})

        with self.assertRaisesRegex(ValueError, "version 1"):
            build_model({"version": 2, "sentences": []})

        with self.assertRaisesRegex(ValueError, "alpha"):
            build_model(
                {"version": 1, "sentences": [{"text": "كلام"}]},
                alpha=0,
            )

    def test_model_json_round_trip_preserves_scoring(self):
        model = build_model(
            {
                "version": 1,
                "sentences": [
                    {"text": "اهلا يا صاحبي"},
                    {"text": "اهلا يا حبيبي"},
                ],
            }
        )
        with tempfile.TemporaryDirectory(
            dir="/tmp",
            prefix="lm-model-test-",
        ) as temporary_directory:
            path = Path(temporary_directory) / "model.json"
            path.write_text(
                json.dumps(model, ensure_ascii=False),
                encoding="utf-8",
            )
            loaded = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(
            score_text("اهلا يا صاحبي", model),
            score_text("اهلا يا صاحبي", loaded),
        )


if __name__ == "__main__":
    unittest.main()
