import unittest

from review import set_caption_status, validate_enrichment


class ReviewTests(unittest.TestCase):
    def test_sets_caption_status_for_segment(self):
        segments = [
            {
                "segment_id": "seg_001",
                "caption": {"text": "caption", "status": "pending"},
            },
        ]

        set_caption_status(segments, "seg_001", "approved")

        self.assertEqual(segments[0]["caption"]["status"], "approved")

    def test_rejects_status_outside_allowed_values(self):
        with self.assertRaisesRegex(ValueError, "invalid caption status"):
            set_caption_status([], "seg_001", "skipped")

        with self.assertRaisesRegex(ValueError, "invalid caption status"):
            validate_enrichment(
                {
                    "segments": [
                        {
                            "segment_id": "seg_001",
                            "caption": {"text": "caption", "status": "skipped"},
                        },
                    ],
                }
            )


if __name__ == "__main__":
    unittest.main()
