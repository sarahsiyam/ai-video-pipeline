import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from export import (
    build_filter_graph,
    collect_word_spans,
    cut_ranges_from_keep,
    shift_caption_times,
    snap_and_pad_keep_intervals,
)
from merge_transcripts import clean_word_timestamps, merge_transcripts


class CutPaddingTests(unittest.TestCase):
    def assertIntervals(self, actual, expected):
        self.assertEqual(len(actual), len(expected), actual)
        for (a_start, a_end), (e_start, e_end) in zip(actual, expected):
            self.assertAlmostEqual(a_start, e_start, places=3)
            self.assertAlmostEqual(a_end, e_end, places=3)

    def test_pads_both_sides_of_a_cut(self):
        result = snap_and_pad_keep_intervals(
            [(0.0, 2.0), (5.0, 10.0)], 10.0, pad_before=0.1, pad_after=0.12
        )
        self.assertIntervals(result, [(0.0, 2.12), (4.9, 10.0)])

    def test_merges_intervals_that_overlap_after_padding(self):
        result = snap_and_pad_keep_intervals(
            [(0.0, 2.0), (2.15, 5.0)], 5.0, pad_before=0.1, pad_after=0.12
        )
        self.assertIntervals(result, [(0.0, 5.0)])

    def test_clamps_to_video_bounds(self):
        result = snap_and_pad_keep_intervals(
            [(0.03, 9.98)], 10.0, pad_before=0.1, pad_after=0.12
        )
        self.assertIntervals(result, [(0.0, 10.0)])

    def test_snaps_to_word_that_straddles_a_boundary(self):
        result = snap_and_pad_keep_intervals(
            [(0.0, 2.0), (5.05, 10.0)],
            10.0,
            kept_words=[(4.9, 5.3)],
            pad_before=0.1,
            pad_after=0.12,
        )
        self.assertIntervals(result, [(0.0, 2.12), (4.8, 10.0)])

    def test_padding_does_not_reach_into_cut_words(self):
        result = snap_and_pad_keep_intervals(
            [(0.0, 2.0), (3.0, 10.0)],
            10.0,
            cut_words=[(2.05, 2.5), (2.85, 2.95)],
            pad_before=0.1,
            pad_after=0.12,
        )
        self.assertIntervals(result, [(0.0, 2.05), (2.95, 10.0)])

    def test_works_without_word_data(self):
        result = snap_and_pad_keep_intervals([(1.0, 3.0)], 10.0, [], [])
        self.assertEqual(len(result), 1)
        self.assertLess(result[0][0], 1.0)
        self.assertGreater(result[0][1], 3.0)

    def test_collect_word_spans_splits_by_cut_action(self):
        transcript = {"segments": [
            {"id": "seg_001", "words": [{"start": 0.0, "end": 0.5}]},
            {"id": "seg_002", "words": [{"start": 1.0, "end": 1.4}, {"start": "bad"}]},
            {"id": "seg_003"},
        ]}
        cut_segments = [
            {"id": "seg_001", "action": "keep"},
            {"id": "seg_002", "action": "cut"},
        ]
        kept, cut = collect_word_spans(transcript, cut_segments)
        self.assertEqual(kept, [(0.0, 0.5)])
        self.assertEqual(cut, [(1.0, 1.4)])

    def test_captions_shift_by_padded_cut_ranges(self):
        keep = snap_and_pad_keep_intervals(
            [(0.0, 2.0), (5.0, 10.0)], 10.0, pad_before=0.1, pad_after=0.12
        )
        cuts = cut_ranges_from_keep(10.0, keep)
        self.assertEqual(len(cuts), 1)
        shifted = shift_caption_times(
            [{"start": 6.0, "end": 7.0, "caption": {"text": "x", "status": "approved"}}],
            cuts,
        )
        removed = 4.9 - 2.12
        self.assertAlmostEqual(shifted[0]["start"], 6.0 - removed, places=3)

    def test_filter_graph_fades_only_internal_joins(self):
        graph, _ = build_filter_graph([(0.0, 2.0), (4.0, 10.0)], total_duration=10.0)
        first = [part for part in graph.split(";") if part.endswith("[a0]")][0]
        second = [part for part in graph.split(";") if part.endswith("[a1]")][0]
        self.assertNotIn("t=in", first)
        self.assertIn("t=out", first)
        self.assertIn("t=in", second)
        self.assertNotIn("t=out", second)


class WordTimestampMergeTests(unittest.TestCase):
    def test_clean_word_timestamps_clips_and_drops_bad_words(self):
        words = clean_word_timestamps(
            [
                {"start": 9.9, "end": 12.0, "word": " كلمة ", "probability": 0.9},
                {"start": 3.0, "end": 3.0, "word": "x"},
                {"start": "bad", "end": 1.0},
            ],
            10.0,
        )
        self.assertEqual(len(words), 1)
        self.assertEqual(words[0]["end"], 10.0)
        self.assertEqual(words[0]["word"], "كلمة")

    def test_merge_keeps_whisper_words_and_cohere_text(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            temp = Path(directory)
            whisper, cohere, output = temp / "w.json", temp / "c.json", temp / "o.json"
            segment = {
                "start": 0.0,
                "end": 2.0,
                "text": "whisper",
                "words": [{
                    "start": 0.1,
                    "end": 0.5,
                    "word": "a",
                    "probability": 0.8,
                }],
            }
            whisper.write_text(
                json.dumps({"source": "1.mp4", "segments": [segment]}),
                encoding="utf-8",
            )
            cohere.write_text(
                json.dumps({
                    "source": "1.mp4",
                    "segments": [{
                        "start": 0.0,
                        "end": 2.0,
                        "text": "cohere text",
                    }],
                }),
                encoding="utf-8",
            )
            with patch("merge_transcripts.get_video_duration", return_value=33.52):
                result = merge_transcripts(
                    Path("1.mp4"),
                    whisper,
                    cohere,
                    output,
                    "cohere",
                )
        merged = result["segments"][0]
        self.assertEqual(merged["text"], "cohere text")
        self.assertEqual(merged["words"][0]["start"], 0.1)


if __name__ == "__main__":
    unittest.main()
