import unittest

from export import (
    calculate_keep_intervals,
    select_approved_captions,
    shift_caption_times,
)


class ExportTests(unittest.TestCase):
    def test_calculates_keep_intervals_around_merged_cuts(self):
        intervals = calculate_keep_intervals(
            10.0,
            [
                {"action": "cut", "start": 2.0, "end": 4.0},
                {"action": "cut", "start": 3.5, "end": 5.0},
                {"action": "review", "start": 6.0, "end": 7.0},
            ],
        )

        self.assertEqual(intervals, [(0.0, 2.0), (5.0, 10.0)])

    def test_shifts_caption_times_by_removed_duration(self):
        captions = [
            {
                "segment_id": "seg_002",
                "start": 5.0,
                "end": 6.0,
                "caption": {"text": "approved", "status": "approved"},
            },
        ]

        shifted = shift_caption_times(captions, [(2.0, 4.0)])

        self.assertEqual((shifted[0]["start"], shifted[0]["end"]), (3.0, 4.0))

    def test_drops_captions_overlapping_cut_ranges(self):
        captions = [
            {
                "segment_id": "seg_001",
                "start": 2.5,
                "end": 3.5,
                "caption": {"text": "removed", "status": "approved"},
            },
        ]

        self.assertEqual(shift_caption_times(captions, [(2.0, 4.0)]), [])

    def test_fails_when_no_caption_is_approved(self):
        with self.assertRaisesRegex(ValueError, "No captions are approved"):
            select_approved_captions(
                [
                    {
                        "segment_id": "seg_001",
                        "start": 0.0,
                        "end": 1.0,
                        "caption": {"text": "pending", "status": "pending"},
                    },
                ],
                [],
            )


if __name__ == "__main__":
    unittest.main()
