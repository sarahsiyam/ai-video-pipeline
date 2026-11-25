import argparse
import json
from pathlib import Path
from typing import Any

from export import ALLOWED_CAPTION_STATUSES


def validate_enrichment(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("enrichment.json must contain a segments array")
    segments = data["segments"]
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("enrichment segments must be objects")
        caption = segment.get("caption")
        if not isinstance(caption, dict):
            raise ValueError(
                f"segment {segment.get('segment_id', '<unknown>')} "
                "must contain a caption object"
            )
        status = caption.get("status")
        if status not in ALLOWED_CAPTION_STATUSES:
            raise ValueError(
                f"segment {segment.get('segment_id', '<unknown>')} "
                f"has invalid caption status: {status}"
            )
    return segments


def set_caption_status(
    segments: list[dict[str, Any]],
    segment_id: str,
    status: str,
) -> None:
    if status not in ALLOWED_CAPTION_STATUSES:
        raise ValueError(f"invalid caption status: {status}")
    matches = [
        segment
        for segment in segments
        if str(segment.get("segment_id", "")) == segment_id
    ]
    if not matches:
        raise ValueError(f"unknown segment_id: {segment_id}")
    if len(matches) > 1:
        raise ValueError(f"duplicate segment_id: {segment_id}")
    matches[0]["caption"]["status"] = status


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Review caption statuses in enrichment.json."
    )
    parser.add_argument("--enrichment", default="enrichment.json")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--list", action="store_true", help="list captions and statuses")
    actions.add_argument("--approve", metavar="SEGMENT_ID")
    actions.add_argument("--reject", metavar="SEGMENT_ID")
    actions.add_argument(
        "--approve-all",
        action="store_true",
        help="approve every caption (testing only)",
    )
    args = parser.parse_args()

    path = Path(args.enrichment)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        segments = validate_enrichment(data)
        if args.list:
            for segment in segments:
                caption = segment["caption"]
                print(
                    f"{segment.get('segment_id', '<unknown>')} "
                    f"[{caption['status']}] "
                    f"{segment.get('start', '?')}-{segment.get('end', '?')}: "
                    f"{caption.get('text', '')}"
                )
            return 0

        if args.approve_all:
            for segment in segments:
                segment["caption"]["status"] = "approved"
            changed = len(segments)
        else:
            status = "approved" if args.approve else "rejected"
            segment_id = args.approve or args.reject
            set_caption_status(segments, segment_id, status)
            changed = 1

        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))

    print(f"Updated {changed} caption status(es) in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
