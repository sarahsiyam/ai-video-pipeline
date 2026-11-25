import unittest

from enrich import build_enrichment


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


if __name__ == "__main__":
    unittest.main()
