import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pipeline


class PipelineLanguageModelTests(unittest.TestCase):
    def test_lm_model_and_nbest_are_forwarded_and_freshness_inputs(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as temporary_directory:
            temp = Path(temporary_directory)
            video = temp / "input.mp4"
            whisper = temp / "whisper.json"
            cohere = temp / "cohere.json"
            model = temp / "lm_model.json"
            nbest = temp / "whisper_nbest.json"
            freshness_inputs = []
            commands = []

            def not_current(output, inputs):
                freshness_inputs.extend(inputs)
                return False

            with (
                patch.object(pipeline, "CORRECTIONS", temp / "missing-corrections.json"),
                patch.object(pipeline, "FINAL_TRANSCRIPT", temp / "transcript_final.json"),
                patch.object(pipeline, "MERGE_STATE", temp / "merge_state.json"),
                patch.object(pipeline, "merge_state_matches", return_value=True),
                patch.object(pipeline, "output_is_newer", side_effect=not_current),
                patch.object(pipeline, "run_stage", side_effect=commands.append),
            ):
                pipeline.run_merge(
                    video,
                    whisper,
                    cohere,
                    "whisper",
                    lm="on",
                    lm_model=model,
                    whisper_nbest=nbest,
                )

            self.assertEqual(freshness_inputs, [video, whisper, model, nbest])
            self.assertIn("--lm", commands[0])
            self.assertIn("on", commands[0])
            self.assertIn("--lm-model", commands[0])
            self.assertIn(str(model), commands[0])
            self.assertIn("--whisper-nbest", commands[0])
            self.assertIn(str(nbest), commands[0])

    def test_lm_off_does_not_add_model_inputs(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as temporary_directory:
            temp = Path(temporary_directory)
            video = temp / "input.mp4"
            whisper = temp / "whisper.json"
            cohere = temp / "cohere.json"
            freshness_inputs = []
            commands = []

            def not_current(output, inputs):
                freshness_inputs.extend(inputs)
                return False

            with (
                patch.object(pipeline, "CORRECTIONS", temp / "missing-corrections.json"),
                patch.object(pipeline, "FINAL_TRANSCRIPT", temp / "transcript_final.json"),
                patch.object(pipeline, "MERGE_STATE", temp / "merge_state.json"),
                patch.object(pipeline, "merge_state_matches", return_value=True),
                patch.object(pipeline, "output_is_newer", side_effect=not_current),
                patch.object(pipeline, "run_stage", side_effect=commands.append),
            ):
                pipeline.run_merge(video, whisper, cohere, "whisper")

            self.assertEqual(freshness_inputs, [video, whisper])
            self.assertIn("--lm", commands[0])
            self.assertIn("off", commands[0])
            self.assertNotIn("--lm-model", commands[0])
            self.assertNotIn("--whisper-nbest", commands[0])

    def test_merge_state_reuses_matching_options_and_detects_mode_changes(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as temporary_directory:
            temp = Path(temporary_directory)
            video = temp / "input.mp4"
            whisper = temp / "whisper.json"
            cohere = temp / "cohere.json"
            model = temp / "lm_model.json"
            state_path = temp / "merge_state.json"
            commands = []

            with (
                patch.object(pipeline, "CORRECTIONS", temp / "corrections.json"),
                patch.object(pipeline, "FINAL_TRANSCRIPT", temp / "transcript_final.json"),
                patch.object(pipeline, "MERGE_STATE", state_path),
                patch.object(pipeline, "output_is_newer", return_value=True),
                patch.object(pipeline, "run_stage", side_effect=commands.append),
            ):
                pipeline.run_merge(
                    video,
                    whisper,
                    cohere,
                    "whisper",
                    lm="on",
                    lm_model=model,
                )
                pipeline.run_merge(
                    video,
                    whisper,
                    cohere,
                    "whisper",
                    lm="on",
                    lm_model=model,
                )
                pipeline.run_merge(
                    video,
                    whisper,
                    cohere,
                    "whisper",
                    lm="off",
                    lm_model=model,
                )
                pipeline.run_merge(
                    video,
                    whisper,
                    cohere,
                    "cohere",
                    lm="off",
                    lm_model=model,
                )

            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(len(commands), 3)
            self.assertEqual(state["lm"], "off")
            self.assertEqual(state["text_source"], "cohere")


if __name__ == "__main__":
    unittest.main()
