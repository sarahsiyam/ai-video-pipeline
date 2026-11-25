import argparse
import json
from pathlib import Path
from typing import Any


VISUAL_IDEAS = {
    "title_card": "Present the segment as a simple title card.",
    "b_roll": "Show supporting footage relevant to the spoken text.",
    "product_shot": "Show a clear close-up of the product.",
    "infographic": "Illustrate the spoken point with a simple graphic.",
    "illustration": "Show an illustration matching the spoken text.",
    "screen_recording": "Show a screen recording relevant to the spoken text.",
}
MOTION_IDEAS = {
    "none": "Keep the visual static; apply no motion.",
    "fade_in": "Fade the visual in.",
    "slide_up": "Slide the visual up into view.",
    "zoom_in": "Gradually zoom in on the visual.",
}


def build_enrichment(
    transcript: dict[str, Any],
    visual_plan: list[Any],
) -> dict[str, Any]:
    transcript_segments = transcript.get("segments")
    if not isinstance(transcript_segments, list):
        raise ValueError("transcript_final.json must contain a segments array")
    if not isinstance(visual_plan, list):
        raise ValueError("visual_plan.json must contain a JSON array")

    text_by_id = {
        str(segment["id"]): str(segment.get("text") or "")
        for segment in transcript_segments
        if isinstance(segment, dict) and "id" in segment
    }

    output_segments = []
    for segment in visual_plan:
        if not isinstance(segment, dict):
            raise ValueError("visual_plan.json items must be objects")
        if segment.get("action") == "cut":
            continue
        segment_id = str(segment.get("segment_id", ""))
        if not segment_id or segment_id not in text_by_id:
            raise ValueError(
                f"visual plan segment {segment_id or '<unknown>'} "
                "has no matching transcript segment"
            )

        visual_type = segment.get("visual_type")
        motion = segment.get("motion")
        if visual_type not in VISUAL_IDEAS:
            raise ValueError(
                f"segment {segment_id} has invalid visual_type: {visual_type}"
            )
        if motion not in MOTION_IDEAS:
            raise ValueError(f"segment {segment_id} has invalid motion: {motion}")

        caption = text_by_id[segment_id]
        output_segments.append({
            "segment_id": segment_id,
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "text": caption,
            # Review status values: pending, approved, or rejected.
            "caption": {
                "text": caption,
                "direction": "rtl",
                "status": "pending",
            },
            "visual_idea": {
                "type": visual_type,
                "text": VISUAL_IDEAS[visual_type],
                "status": "pending",
            },
            "motion_idea": {
                "type": motion,
                "text": MOTION_IDEAS[motion],
                "status": "pending",
            },
            "egyptian_colloquial_title": None,
        })

    return {"version": 1, "segments": output_segments}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def main() -> int:
    parser = argparse.ArgumentParser(description="Create rule-based enrichment data.")
    parser.add_argument("--transcript", default="transcript_final.json")
    parser.add_argument("--visual-plan", default="visual_plan.json")
    parser.add_argument("--output", default="enrichment.json")
    args = parser.parse_args()

    try:
        transcript = _read_json(Path(args.transcript))
        visual_plan = _read_json(Path(args.visual_plan))
        if not isinstance(transcript, dict):
            raise ValueError("transcript_final.json must contain a JSON object")
        result = build_enrichment(transcript, visual_plan)
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
