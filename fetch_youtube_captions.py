import argparse
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi


VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(value: str) -> str:
    value = value.strip()
    if VIDEO_ID_PATTERN.fullmatch(value):
        return value

    parsed = urlparse(value if "://" in value else f"https://{value}")
    host = (parsed.hostname or "").lower()
    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/", 1)[0]
    elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtube-nocookie.com"}:
        video_id = parse_qs(parsed.query).get("v", [""])[0]
        if not video_id:
            path_parts = parsed.path.strip("/").split("/")
            if len(path_parts) == 2 and path_parts[0] in {"embed", "shorts", "live"}:
                video_id = path_parts[1]
    else:
        raise ValueError("provide a YouTube video ID or a supported YouTube URL")

    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise ValueError("could not extract a valid YouTube video ID")
    return video_id


def fetch_arabic_auto_captions(video_id_or_url: str) -> dict:
    video_id = extract_video_id(video_id_or_url)
    transcript_list = YouTubeTranscriptApi().list(video_id)
    transcript = transcript_list.find_generated_transcript(["ar"])
    lines = transcript.fetch()

    return {
        "video_id": video_id,
        "language": "ar",
        "is_generated": True,
        "segments": [
            {
                "text": line.text,
                "start": float(line.start),
                "duration": float(line.duration),
            }
            for line in lines
        ],
    }


def save_captions(
    video_id_or_url: str,
    output_path: Path | None = None,
) -> Path:
    video_id = extract_video_id(video_id_or_url)
    data = fetch_arabic_auto_captions(video_id)
    path = output_path or Path("/tmp") / f"youtube_captions_{video_id}.json"
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch YouTube auto-generated Arabic captions to a JSON file."
    )
    parser.add_argument("video", help="YouTube URL or 11-character video ID")
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON output path (default: /tmp/youtube_captions_<video_id>.json)",
    )
    args = parser.parse_args()

    try:
        output_path = save_captions(args.video, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved Arabic auto-captions to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
