import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze import analyze, classify_segment
from language_model import build_model
from merge_transcripts import merge_transcripts


class MergeAndAnalyzeTests(unittest.TestCase):
    def setUp(self):
        self.video = Path("1.mp4")
        self.temp_directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.temp = Path(self.temp_directory.name)
        self.whisper = self.temp / "whisper.json"
        self.cohere = self.temp / "cohere.json"
        self.output = self.temp / "transcript_final.json"

    def tearDown(self):
        self.temp_directory.cleanup()

    def write_sources(self, whisper_segments, cohere_segments):
        self.whisper.write_text(
            json.dumps({"source": "1.mp4", "segments": whisper_segments}),
            encoding="utf-8",
        )
        self.cohere.write_text(
            json.dumps({"source": "1.mp4", "segments": cohere_segments}),
            encoding="utf-8",
        )

    def merge_sources(
        self,
        corrections_path=None,
        lm_model_path=None,
        whisper_nbest_path=None,
    ):
        with patch("merge_transcripts.get_video_duration", return_value=33.52):
            return merge_transcripts(
                self.video,
                self.whisper,
                self.cohere,
                self.output,
                "cohere",
                corrections_path,
                lm_model_path,
                whisper_nbest_path,
            )

    def write_language_model(self):
        model = build_model({
            "version": 1,
            "sentences": [
                {"text": "انا بحب الشاي"},
                {"text": "انا بحب الشاي جدا"},
                {"text": "انا بحب الشاي كل يوم"},
                {"text": "انا بحب الشاي دائما"},
                {"text": "انا بحب القهوة"},
            ],
        })
        path = self.temp / "lm_model.json"
        path.write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")
        return path

    def test_empty_cohere_falls_back_to_whisper(self):
        self.write_sources(
            [{"start": 0.0, "end": 1.0, "text": "النص الصحيح"}],
            [{"start": 0.0, "end": 1.0, "text": ""}],
        )
        result = self.merge_sources()
        segment = result["segments"][0]
        self.assertEqual(segment["text"], "النص الصحيح")
        self.assertEqual(segment["text_source"], "whisper")

    def test_disagreement_sets_review(self):
        self.write_sources(
            [{"start": 0.0, "end": 2.0, "text": "اشتركوا في القناة"}],
            [{"start": 0.0, "end": 2.0, "text": "نص مختلف تماما"}],
        )
        result = self.merge_sources()
        segment = result["segments"][0]
        self.assertTrue(segment["review_required"])
        self.assertEqual(segment["review_reason"], "text_sources_disagree")

    def test_similarity_below_40_sets_review(self):
        self.write_sources(
            [{"start": 0.0, "end": 2.0, "text": "كلام واحد"}],
            [{"start": 0.0, "end": 2.0, "text": "عبارة مختلفة تماما"}],
        )
        result = self.merge_sources()
        segment = result["segments"][0]
        self.assertLess(segment["text_similarity"], 0.40)
        self.assertTrue(segment["review_required"])
        self.assertEqual(segment["review_reason"], "text_sources_disagree")

    def test_standalone_filler_is_cut(self):
        result = classify_segment(
            {"id": "seg_001", "start": 0.0, "end": 1.0, "text": "اممم"}
        )
        self.assertEqual(result["action"], "cut")
        self.assertEqual(result["reason"], "filler")

    def test_useful_sentence_containing_يعني_is_keep(self):
        result = classify_segment(
            {
                "id": "seg_001",
                "start": 0.0,
                "end": 2.0,
                "text": "يعني احنا هنروح السوق النهاردة",
            }
        )
        self.assertEqual(result["action"], "keep")

    def test_standalone_hallucination_is_cut(self):
        result = classify_segment(
            {
                "id": "seg_001",
                "start": 0.0,
                "end": 2.0,
                "text": "اشتركوا في القناة",
            }
        )
        self.assertEqual(result["action"], "cut")
        self.assertEqual(result["reason"], "hallucination")

    def test_short_unintelligible_segment_is_short_noise(self):
        result = classify_segment(
            {"id": "seg_001", "start": 0.0, "end": 0.5, "text": "نقر"}
        )
        self.assertEqual(result["action"], "cut")
        self.assertEqual(result["reason"], "short_noise")

    def test_timestamps_are_clipped_and_ids_are_sequential(self):
        self.write_sources(
            [{"start": 0.0, "end": 49.66, "text": "نص الاختبار"}],
            [{"start": 0.0, "end": 49.66, "text": "نص الاختبار"}],
        )
        result = self.merge_sources()
        segment = result["segments"][0]
        self.assertLessEqual(segment["end"], 33.52)
        self.assertEqual(segment["id"], "seg_001")
        self.assertEqual(segment["duration"], round(segment["end"] - segment["start"], 2))

        ids = [item["id"] for item in result["segments"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, [f"seg_{index:03d}" for index in range(1, len(ids) + 1)])

    def test_correction_applies_only_to_target_segment(self):
        self.write_sources(
            [
                {"start": 0.0, "end": 1.0, "text": "على ذوق مشنوق"},
                {"start": 1.0, "end": 2.0, "text": "ذوق مشنوق مرة أخرى"},
            ],
            [
                {"start": 0.0, "end": 1.0, "text": "على ذوق مشنوق"},
                {"start": 1.0, "end": 2.0, "text": "ذوق مشنوق مرة أخرى"},
            ],
        )
        corrections = self.temp / "corrections.json"
        corrections.write_text(
            json.dumps({
                "version": 1,
                "corrections": [
                    {
                        "video": "1.mp4",
                        "segment_id": "seg_001",
                        "find": "ذوق مشنوق",
                        "replace": "لقمة حلوة",
                    },
                ],
            }, ensure_ascii=False),
            encoding="utf-8",
        )

        result = self.merge_sources(corrections)

        first, second = result["segments"]
        self.assertEqual(first["text"], "على لقمة حلوة")
        self.assertEqual(first["whisper_text"], "على ذوق مشنوق")
        self.assertEqual(first["cohere_text"], "على ذوق مشنوق")
        self.assertEqual(second["text"], "ذوق مشنوق مرة أخرى")

    def test_missing_correction_text_raises_clear_error(self):
        self.write_sources(
            [{"start": 0.0, "end": 1.0, "text": "some text"}],
            [{"start": 0.0, "end": 1.0, "text": "some text"}],
        )
        corrections = self.temp / "corrections.json"
        corrections.write_text(
            json.dumps({
                "version": 1,
                "corrections": [{
                    "video": "1.mp4",
                    "segment_id": "seg_001",
                    "find": "missing",
                    "replace": "replacement",
                }],
            }),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "found 0"):
            self.merge_sources(corrections)

    def test_repeated_correction_text_raises_clear_error(self):
        self.write_sources(
            [{"start": 0.0, "end": 1.0, "text": "repeat repeat"}],
            [{"start": 0.0, "end": 1.0, "text": "repeat repeat"}],
        )
        corrections = self.temp / "corrections.json"
        corrections.write_text(
            json.dumps({
                "version": 1,
                "corrections": [{
                    "video": "1.mp4",
                    "segment_id": "seg_001",
                    "find": "repeat",
                    "replace": "once",
                }],
            }),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "found 2"):
            self.merge_sources(corrections)

    def test_missing_corrections_file_leaves_text_unchanged(self):
        self.write_sources(
            [{"start": 0.0, "end": 1.0, "text": "ذوق مشنوق"}],
            [{"start": 0.0, "end": 1.0, "text": "ذوق مشنوق"}],
        )

        result = self.merge_sources(self.temp / "not-present.json")

        self.assertEqual(result["segments"][0]["text"], "ذوق مشنوق")

    def test_lm_ranks_candidates_and_keeps_raw_source_text(self):
        self.write_sources(
            [{"start": 0.0, "end": 1.0, "text": "انا بحب الشاي"}],
            [{"start": 0.0, "end": 1.0, "text": "انا بحب القهوة"}],
        )

        result = self.merge_sources(lm_model_path=self.write_language_model())

        segment = result["segments"][0]
        self.assertEqual(segment["text"], "انا بحب الشاي")
        self.assertEqual(segment["text_source"], "whisper")
        self.assertEqual(segment["whisper_text"], "انا بحب الشاي")
        self.assertEqual(segment["cohere_text"], "انا بحب القهوة")

    def test_lm_does_not_reintroduce_guard_rejected_cohere_text(self):
        self.write_sources(
            [{"start": 0.0, "end": 1.0, "text": "انا بحب الشاي"}],
            [{"start": 0.0, "end": 1.0, "text": "no"}],
        )
        model = build_model({
            "version": 1,
            "sentences": [
                {"text": "انا بحب الشاي"},
                {"text": "انا بحب الشاي جدا"},
                {"text": "انا بحب الشاي كل يوم"},
                {"text": "no"},
            ],
        })
        model_path = self.temp / "lm_model.json"
        model_path.write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")

        result = self.merge_sources(lm_model_path=model_path)

        segment = result["segments"][0]
        self.assertEqual(segment["text"], "انا بحب الشاي")
        self.assertEqual(segment["text_source"], "whisper")
        self.assertEqual(segment["cohere_text"], "no")

    def test_correction_target_bypasses_lm_and_preserves_raw_text(self):
        self.write_sources(
            [{"start": 0.0, "end": 1.0, "text": "ذوق مشنوق"}],
            [{"start": 0.0, "end": 1.0, "text": "ذوق مشنوق"}],
        )
        corrections = self.temp / "corrections.json"
        corrections.write_text(
            json.dumps({
                "version": 1,
                "corrections": [{
                    "video": "1.mp4",
                    "segment_id": "seg_001",
                    "find": "ذوق مشنوق",
                    "replace": "لقمة حلوة",
                }],
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        model_path = self.write_language_model()

        result = self.merge_sources(corrections, model_path)

        segment = result["segments"][0]
        self.assertEqual(segment["text"], "لقمة حلوة")
        self.assertEqual(segment["whisper_text"], "ذوق مشنوق")
        self.assertEqual(segment["cohere_text"], "ذوق مشنوق")

    def test_lm_can_rank_whisper_nbest_alternatives(self):
        self.write_sources(
            [{"start": 0.0, "end": 1.0, "text": "انا بحب القهوة"}],
            [{"start": 0.0, "end": 1.0, "text": "انا بحب العصير"}],
        )
        model_path = self.write_language_model()
        nbest_path = self.temp / "whisper_nbest.json"
        nbest_path.write_text(
            json.dumps({
                "version": 1,
                "source": "1.mp4",
                "segments": [{
                    "start": 0.0,
                    "end": 1.0,
                    "alternatives": ["انا بحب الشاي"],
                }],
            }, ensure_ascii=False),
            encoding="utf-8",
        )

        result = self.merge_sources(
            lm_model_path=model_path,
            whisper_nbest_path=nbest_path,
        )

        segment = result["segments"][0]
        self.assertEqual(segment["text"], "انا بحب الشاي")
        self.assertEqual(segment["text_source"], "whisper")
        self.assertEqual(segment["whisper_text"], "انا بحب القهوة")

    def test_summary_counts_are_correct(self):
        data = {
            "source": "1.mp4",
            "segments": [
                {"id": "seg_001", "start": 0.0, "end": 2.0, "text": "كلام طبيعي"},
                {"id": "seg_002", "start": 2.0, "end": 3.0, "text": "اممم"},
                {
                    "id": "seg_003",
                    "start": 3.0,
                    "end": 5.0,
                    "text": "نص غير واضح",
                    "review_required": True,
                },
            ],
        }
        result = analyze(data, duration=33.52)
        summary = result["summary"]
        self.assertEqual(summary["total_segments"], 3)
        self.assertEqual(summary["keep"], 1)
        self.assertEqual(summary["cut"], 1)
        self.assertEqual(summary["review"], 1)
        self.assertEqual(summary["estimated_kept_duration"], 2.0)
        self.assertEqual(summary["estimated_cut_duration"], 1.0)


if __name__ == "__main__":
    unittest.main()
