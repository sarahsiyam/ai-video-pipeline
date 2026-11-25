import argparse
import json
from pathlib import Path
from typing import Any


PRODUCT_KEYWORDS = (
    "كيري",
    "جبنة",
    "جبن",
    "قشطة",
)
TITLE_CARD_KEYWORDS = (
    "بتبدأ",
    "تبدأ",
    "اهلا",
    "أهلا",
    "مقدمة",
    "welcome",
    "introduction",
)
INFOGRAPHIC_KEYWORDS = (
    "الطاقة",
    "طاقة",
    "فيتامين",
    "كالسيوم",
)
SCREEN_KEYWORDS = (
    "تطبيق",
    "شاشة",
    "موقع",
    "screen",
    "app",
    "website",
)
ILLUSTRATION_KEYWORDS = (
    "حلم",
    "خيال",
    "تخيل",
)


def _contains_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    lowered_text = text.casefold()
    return any(keyword.casefold() in lowered_text for keyword in keywords)


def _visual_type(text: str) -> str:
    if _contains_keyword(text, SCREEN_KEYWORDS):
        return "screen_recording"
    if _contains_keyword(text, TITLE_CARD_KEYWORDS):
        return "title_card"
    if _contains_keyword(text, PRODUCT_KEYWORDS):
        return "product_shot"
    if _contains_keyword(text, INFOGRAPHIC_KEYWORDS):
        return "infographic"
    if _contains_keyword(text, ILLUSTRATION_KEYWORDS):
        return "illustration"
    return "b_roll"


def _title(text: str, segment_id: str) -> str:
    title = " ".join(text.split())
    if not title:
        return f"Segment {segment_id}"
    if len(title) > 80:
        title = title[:77].rsplit(" ", 1)[0] + "..."
    return title


def _visual_details(visual_type: str, duration: float) -> tuple[str, str, str]:
    if visual_type == "title_card":
        return "fade_in", "soft_hit", "medium"
    if visual_type == "product_shot":
        return "zoom_in", "light_pop", "high"
    if visual_type == "infographic":
        return "slide_up", "soft_hit", "medium"
    if visual_type == "illustration":
        return "fade_in", "none", "medium"
    if visual_type == "screen_recording":
        return "none", "none", "medium"
    if duration <= 2:
        return "fade_in", "none", "low"
    return "fade_in", "none", "medium"


def build_visual_plan(
    transcript: dict[str, Any],
    cut_list: dict[str, Any],
) -> list[dict[str, Any]]:
    transcript_segments = transcript.get("segments")
    cut_segments = cut_list.get("segments")
    if not isinstance(transcript_segments, list):
        raise ValueError("transcript_final.json must contain a segments array")
    if not isinstance(cut_segments, list):
        raise ValueError("cut_list.json must contain a segments array")

    text_by_id = {
        str(segment["id"]): str(segment.get("text", ""))
        for segment in transcript_segments
        if isinstance(segment, dict) and "id" in segment
    }

    plan = []
    for segment in cut_segments:
        if not isinstance(segment, dict):
            raise ValueError("cut_list.json segments must be objects")
        action = segment.get("action")
        if action == "cut":
            continue
        if action not in ("keep", "review"):
            raise ValueError(
                f"segment {segment.get('id', '<unknown>')} has invalid action: {action}"
            )

        segment_id = str(segment.get("id", ""))
        text = text_by_id.get(segment_id, str(segment.get("text", "")))
        start = float(segment["start"])
        end = float(segment["end"])
        visual_type = _visual_type(text)
        motion, sfx, priority = _visual_details(visual_type, max(0.0, end - start))
        if action == "review":
            priority = "review"

        plan.append({
            "segment_id": segment_id,
            "start": start,
            "end": end,
            "visual_type": visual_type,
            "title": _title(text, segment_id),
            "motion": motion,
            "sfx": sfx,
            "priority": priority,
        })
    return plan


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a heuristic visual plan.")
    parser.add_argument("--transcript", default="transcript_final.json")
    parser.add_argument("--cut-list", default="cut_list.json")
    parser.add_argument("--output", default="visual_plan.json")
    args = parser.parse_args()

    try:
        plan = build_visual_plan(
            _read_json(Path(args.transcript)),
            _read_json(Path(args.cut_list)),
        )
        Path(args.output).write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
