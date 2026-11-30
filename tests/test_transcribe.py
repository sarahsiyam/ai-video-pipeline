import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import transcribe


class TranscribeOptionTests(unittest.TestCase):
    def test_vad_stays_on_by_default_and_no_vad_disables_it(self):
        defaults = transcribe.parse_args(["input.mp4", "tiny", "output.json"])
        self.assertFalse(defaults.no_vad)
        self.assertFalse(defaults.clean_vocals)

        model = SimpleNamespace(
            transcribe=Mock(return_value=(
                [SimpleNamespace(start=0, end=1, text="مرحبا", words=None)],
                SimpleNamespace(language="ar"),
            ))
        )
        with tempfile.TemporaryDirectory(dir="/tmp") as temporary_directory:
            default_output = Path(temporary_directory) / "default.json"
            no_vad_output = Path(temporary_directory) / "no-vad.json"
            with (
                patch.object(transcribe, "WhisperModel", return_value=model),
                patch.object(transcribe, "get_video_duration", return_value=1),
            ):
                transcribe.main(
                    ["input.mp4", "tiny", str(default_output)]
                )
                self.assertTrue(model.transcribe.call_args.kwargs["vad_filter"])
                transcribe.main(
                    [
                        "input.mp4",
                        "tiny",
                        str(no_vad_output),
                        "--no-vad",
                    ]
                )

            self.assertTrue(default_output.is_file())
            self.assertEqual(
                json.loads(no_vad_output.read_text(encoding="utf-8"))["segments"][0][
                    "text"
                ],
                "مرحبا",
            )
            self.assertFalse(model.transcribe.call_args.kwargs["vad_filter"])

    def test_clean_vocals_runs_demucs_and_ffmpeg_before_transcribing(self):
        commands = []

        def fake_run(command, check):
            commands.append(command)
            if command[0] == "demucs":
                output_directory = Path(command[command.index("-o") + 1])
                vocals_path = (
                    output_directory / "htdemucs" / "input" / "vocals.wav"
                )
                vocals_path.parent.mkdir(parents=True)
                vocals_path.touch()

        model = SimpleNamespace(
            transcribe=Mock(return_value=(
                [],
                SimpleNamespace(language="ar"),
            ))
        )
        with tempfile.TemporaryDirectory(dir="/tmp") as temporary_directory:
            output_path = Path(temporary_directory) / "transcript.json"
            with (
                patch.object(transcribe.subprocess, "run", side_effect=fake_run),
                patch.object(transcribe, "WhisperModel", return_value=model),
                patch.object(transcribe, "get_video_duration", return_value=1),
            ):
                transcribe.main(
                    [
                        "input.mp4",
                        "tiny",
                        str(output_path),
                        "--clean-vocals",
                    ]
                )

            self.assertEqual([command[0] for command in commands], ["demucs", "ffmpeg"])
            self.assertIn("--two-stems=vocals", commands[0])
            self.assertIn("highpass=f=80,lowpass=f=8000,loudnorm", commands[1])
            self.assertEqual(
                Path(model.transcribe.call_args.args[0]).name,
                "vocals_clean.wav",
            )
            self.assertTrue(output_path.is_file())


if __name__ == "__main__":
    unittest.main()
