import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from enrich import build_enrichment, main as enrich_main


class EnrichmentTests(unittest.TestCase):
    def setUp(self):
        self.transcript = {
            "segments": [
                {
                    "id": "seg_001",
                    "start": 1.0,
                    "end": 3.5,
                    "text": "كيري بطعمها الغني",
                },
            ],
        }

    def test_builds_pending_caption_visual_and_motion_items(self):
        result = build_enrichment(
            self.transcript,
            [
                {
                    "segment_id": "seg_001",
                    "start": 1.0,
                    "end": 3.5,
                    "visual_type": "product_shot",
                    "title": "كيري بطعمها الغني",
                    "motion": "zoom_in",
                    "sfx": "light_pop",
                    "priority": "high",
                },
            ],
        )

        self.assertEqual(result["version"], 1)
        self.assertEqual(
            result["segments"],
            [
                {
                    "segment_id": "seg_001",
                    "start": 1.0,
                    "end": 3.5,
                    "text": "كيري بطعمها الغني",
                    "caption": {
                        "text": "كيري بطعمها الغني",
                        "direction": "rtl",
                        "status": "pending",
                    },
                    "visual_idea": {
                        "type": "product_shot",
                        "text": "Show a clear close-up of the product.",
                        "status": "pending",
                    },
                    "motion_idea": {
                        "type": "zoom_in",
                        "text": "Gradually zoom in on the visual.",
                        "status": "pending",
                    },
                    "egyptian_colloquial_title": None,
                },
            ],
        )

    def test_skips_cut_segments(self):
        result = build_enrichment(
            self.transcript,
            [
                {
                    "segment_id": "seg_002",
                    "start": 3.5,
                    "end": 4.0,
                    "visual_type": "b_roll",
                    "motion": "fade_in",
                    "action": "cut",
                },
                {
                    "segment_id": "seg_001",
                    "start": 1.0,
                    "end": 3.5,
                    "visual_type": "product_shot",
                    "motion": "zoom_in",
                },
            ],
        )

        self.assertEqual(
            [segment["segment_id"] for segment in result["segments"]],
            ["seg_001"],
        )

    def test_rejects_visual_plan_segments_without_transcript_text(self):
        with self.assertRaisesRegex(ValueError, "no matching transcript segment"):
            build_enrichment(
                self.transcript,
                [
                    {
                        "segment_id": "seg_002",
                        "start": 3.5,
                        "end": 4.0,
                        "visual_type": "b_roll",
                        "motion": "fade_in",
                    },
                ],
            )

    def rebuild_with_previous_statuses(
        self,
        previous_segments,
        transcript_segments,
    ):
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="enrich-review-") as temp:
            root = Path(temp)
            transcript_path = root / "transcript.json"
            visual_plan_path = root / "visual_plan.json"
            output_path = root / "enrichment.json"
            transcript_path.write_text(
                json.dumps({"segments": transcript_segments}, ensure_ascii=False),
                encoding="utf-8",
            )
            visual_plan = [
                {
                    "segment_id": segment["id"],
                    "start": segment["start"],
                    "end": segment["end"],
                    "visual_type": "b_roll",
                    "motion": "fade_in",
                }
                for segment in transcript_segments
            ]
            visual_plan_path.write_text(
                json.dumps(visual_plan, ensure_ascii=False),
                encoding="utf-8",
            )
            output_path.write_text(
                json.dumps({"version": 1, "segments": previous_segments}),
                encoding="utf-8",
            )
            with patch(
                "sys.argv",
                [
                    "enrich.py",
                    "--transcript",
                    str(transcript_path),
                    "--visual-plan",
                    str(visual_plan_path),
                    "--output",
                    str(output_path),
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(enrich_main(), 0)
            return json.loads(output_path.read_text(encoding="utf-8"))["segments"]

    def test_rebuild_keeps_approval_for_same_id_and_text(self):
        segments = self.rebuild_with_previous_statuses(
            [
                {
                    "segment_id": "seg_001",
                    "caption": {"text": "same text", "status": "approved"},
                },
            ],
            [{"id": "seg_001", "start": 0, "end": 1, "text": "same text"}],
        )

        self.assertEqual(segments[0]["caption"]["status"], "approved")

    def test_rebuild_resets_status_when_text_changes(self):
        segments = self.rebuild_with_previous_statuses(
            [
                {
                    "segment_id": "seg_001",
                    "caption": {"text": "old text", "status": "approved"},
                },
            ],
            [{"id": "seg_001", "start": 0, "end": 1, "text": "new text"}],
        )

        self.assertEqual(segments[0]["caption"]["status"], "pending")

    def test_rebuild_leaves_new_segment_pending(self):
        segments = self.rebuild_with_previous_statuses(
            [
                {
                    "segment_id": "seg_old",
                    "caption": {"text": "old text", "status": "approved"},
                },
            ],
            [{"id": "seg_new", "start": 0, "end": 1, "text": "new text"}],
        )

        self.assertEqual(segments[0]["caption"]["status"], "pending")

    def test_rebuild_keeps_rejection_for_same_id_and_text(self):
        segments = self.rebuild_with_previous_statuses(
            [
                {
                    "segment_id": "seg_001",
                    "caption": {"text": "same text", "status": "rejected"},
                },
            ],
            [{"id": "seg_001", "start": 0, "end": 1, "text": "same text"}],
        )

        self.assertEqual(segments[0]["caption"]["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
