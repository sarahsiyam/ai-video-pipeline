import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fetch_youtube_captions import save_captions


class FetchYouTubeCaptionsTests(unittest.TestCase):
    def test_saves_mocked_generated_arabic_caption_lines(self):
        transcript = SimpleNamespace(
            fetch=lambda: [
                SimpleNamespace(text="مرحبا", start=0.25, duration=1.5),
                SimpleNamespace(text="أهلا", start=1.75, duration=0.8),
            ]
        )
        transcript_list = SimpleNamespace(
            find_generated_transcript=lambda languages: transcript
        )
        api = SimpleNamespace(list=lambda video_id: transcript_list)

        with tempfile.TemporaryDirectory(
            dir="/tmp",
            prefix="youtube-captions-test-",
        ) as temporary_directory:
            output_path = Path(temporary_directory) / "captions.json"
            with patch(
                "fetch_youtube_captions.YouTubeTranscriptApi",
                return_value=api,
            ):
                saved_path = save_captions(
                    "https://www.youtube.com/watch?v=abcdefghijk",
                    output_path,
                )

            data = json.loads(saved_path.read_text(encoding="utf-8"))

        self.assertEqual(saved_path, output_path)
        self.assertEqual(data["video_id"], "abcdefghijk")
        self.assertEqual(data["language"], "ar")
        self.assertTrue(data["is_generated"])
        self.assertEqual(
            data["segments"],
            [
                {"text": "مرحبا", "start": 0.25, "duration": 1.5},
                {"text": "أهلا", "start": 1.75, "duration": 0.8},
            ],
        )


if __name__ == "__main__":
    unittest.main()
