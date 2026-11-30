import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import cut_review_app


class CutReviewAppTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(
            dir="/tmp",
            prefix="cut-review-test-",
        )
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        self.cut_list_path = root / "cut_list.json"
        self.enrichment_path = root / "enrichment.json"
        self.transcript_path = root / "transcript_final.json"
        self.cut_list_path.write_text(
            json.dumps(
                {
                    "version": 2,
                    "source": "test.mp4",
                    "segments": [
                        {
                            "id": "seg_001",
                            "start": 0.0,
                            "end": 1.0,
                            "text": "نص قديم",
                            "action": "keep",
                            "reason": "speech",
                            "review_required": False,
                        },
                        {
                            "id": "seg_002",
                            "start": 1.0,
                            "end": 2.0,
                            "text": "مقطع مقصوص",
                            "action": "cut",
                            "reason": "filler",
                            "review_required": False,
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.enrichment_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "segments": [
                        {
                            "segment_id": "seg_001",
                            "start": 0.0,
                            "end": 1.0,
                            "text": "نص قديم",
                            "caption": {
                                "text": "نص قديم",
                                "direction": "rtl",
                                "status": "approved",
                            },
                            "visual_idea": {
                                "type": "b_roll",
                                "text": "Show supporting footage relevant to the spoken text.",
                                "status": "pending",
                            },
                            "motion_idea": {
                                "type": "fade_in",
                                "text": "Fade the visual in.",
                                "status": "pending",
                            },
                            "egyptian_colloquial_title": None,
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.transcript_path.write_text(
            json.dumps(
                {
                    "segments": [
                        {
                            "id": "seg_001",
                            "start": 0.0,
                            "end": 1.0,
                            "text": "نص قديم",
                        },
                        {
                            "id": "seg_002",
                            "start": 1.0,
                            "end": 2.0,
                            "text": "مقطع مقصوص",
                        },
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.path_patches = (
            patch.object(cut_review_app, "CUT_LIST_PATH", self.cut_list_path),
            patch.object(cut_review_app, "ENRICHMENT_PATH", self.enrichment_path),
            patch.object(cut_review_app, "TRANSCRIPT_PATH", self.transcript_path),
        )
        for path_patch in self.path_patches:
            path_patch.start()
            self.addCleanup(path_patch.stop)
        self.client = TestClient(cut_review_app.app)

    def read_json(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_list_endpoint_returns_all_cut_fields_and_serves_page(self):
        response = self.client.get("/api/segments")

        self.assertEqual(response.status_code, 200)
        segments = response.json()["segments"]
        self.assertEqual([segment["id"] for segment in segments], ["seg_001", "seg_002"])
        self.assertEqual(
            {
                key: segments[0][key]
                for key in ("start", "end", "text", "action", "reason", "review_required")
            },
            {
                "start": 0.0,
                "end": 1.0,
                "text": "نص قديم",
                "action": "keep",
                "reason": "speech",
                "review_required": False,
            },
        )
        self.assertEqual(segments[0]["caption_status"], "approved")
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_saving_text_updates_both_files_and_resets_approval(self):
        response = self.client.put(
            "/api/segments/seg_001",
            json={"action": "keep", "text": "النص المصحح"},
        )

        self.assertEqual(response.status_code, 200)
        cut_segment = self.read_json(self.cut_list_path)["segments"][0]
        enrichment_segment = self.read_json(self.enrichment_path)["segments"][0]
        self.assertEqual(cut_segment["text"], "النص المصحح")
        self.assertEqual(cut_segment["action"], "keep")
        self.assertEqual(enrichment_segment["text"], "النص المصحح")
        self.assertEqual(enrichment_segment["caption"]["text"], "النص المصحح")
        self.assertEqual(enrichment_segment["caption"]["status"], "pending")

    def test_same_caption_text_preserves_approval_and_status_endpoint_works(self):
        response = self.client.put(
            "/api/segments/seg_001",
            json={"action": "cut", "text": "نص قديم"},
        )

        self.assertEqual(response.status_code, 200)
        enrichment_segment = self.read_json(self.enrichment_path)["segments"][0]
        self.assertEqual(enrichment_segment["caption"]["status"], "approved")

        response = self.client.put(
            "/api/segments/seg_001/caption",
            json={"status": "rejected"},
        )

        self.assertEqual(response.status_code, 200)
        enrichment_segment = self.read_json(self.enrichment_path)["segments"][0]
        self.assertEqual(enrichment_segment["caption"]["status"], "rejected")

    def test_reactivating_cut_segment_creates_pending_caption(self):
        response = self.client.put(
            "/api/segments/seg_002",
            json={"action": "keep", "text": "النص الجديد للمقطع"},
        )

        self.assertEqual(response.status_code, 200)
        enrichment = self.read_json(self.enrichment_path)
        created = next(
            segment
            for segment in enrichment["segments"]
            if segment["segment_id"] == "seg_002"
        )
        self.assertEqual(created["caption"]["text"], "النص الجديد للمقطع")
        self.assertEqual(created["caption"]["status"], "pending")

    def test_invalid_action_and_unknown_segment_are_rejected(self):
        invalid_action = self.client.put(
            "/api/segments/seg_001",
            json={"action": "review", "text": "نص قديم"},
        )
        unknown_segment = self.client.put(
            "/api/segments/unknown",
            json={"action": "keep", "text": "نص"},
        )

        self.assertEqual(invalid_action.status_code, 422)
        self.assertEqual(unknown_segment.status_code, 404)


if __name__ == "__main__":
    unittest.main()
