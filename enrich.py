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
CAPTION_STATUSES = {"pending", "approved", "rejected"}


def _previous_caption_statuses(
    previous_enrichment: dict[str, Any] | None,
) -> dict[tuple[str, str], str]:
    if previous_enrichment is None:
        return {}
    previous_segments = previous_enrichment.get("segments")
    if not isinstance(previous_segments, list):
        raise ValueError("previous enrichment must contain a segments array")

    statuses = {}
    for segment in previous_segments:
        if not isinstance(segment, dict):
            raise ValueError("previous enrichment segments must be objects")
        caption = segment.get("caption")
        if not isinstance(caption, dict):
            raise ValueError(
                f"previous segment {segment.get('segment_id', '<unknown>')} "
                "must contain a caption object"
            )
        status = caption.get("status")
        if status not in CAPTION_STATUSES:
            raise ValueError(
                f"previous segment {segment.get('segment_id', '<unknown>')} "
                f"has invalid caption status: {status}"
            )
        segment_id = segment.get("segment_id")
        text = caption.get("text")
        if (
            status in {"approved", "rejected"}
            and isinstance(segment_id, str)
            and isinstance(text, str)
        ):
            statuses[(segment_id, text)] = status
    return statuses


def build_enrichment(
    transcript: dict[str, Any],
    visual_plan: list[Any],
    previous_enrichment: dict[str, Any] | None = None,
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
    previous_statuses = _previous_caption_statuses(previous_enrichment)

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
                "status": previous_statuses.get(
                    (segment_id, caption),
                    "pending",
                ),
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
        output_path = Path(args.output)
        previous_enrichment = (
            _read_json(output_path) if output_path.is_file() else None
        )
        if not isinstance(transcript, dict):
            raise ValueError("transcript_final.json must contain a JSON object")
        if (
            previous_enrichment is not None
            and not isinstance(previous_enrichment, dict)
        ):
            raise ValueError("previous enrichment must contain a JSON object")
        result = build_enrichment(transcript, visual_plan, previous_enrichment)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
