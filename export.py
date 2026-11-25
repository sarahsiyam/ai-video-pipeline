import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from video_utils import get_video_duration


ALLOWED_CAPTION_STATUSES = {"pending", "approved", "rejected"}
CUT_ACTIONS = {"keep", "cut", "review"}

# Cut-accuracy settings in seconds.
CUT_PAD_BEFORE_SECONDS = 0.10
CUT_PAD_AFTER_SECONDS = 0.12
MAX_WORD_SNAP_SECONDS = 0.35
MIN_KEEP_SECONDS = 0.05
AUDIO_FADE_SECONDS = 0.025
_EPS = 1e-6


def _time(value: Any, description: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} must be a number") from error
    if not math.isfinite(result):
        raise ValueError(f"{description} must be finite")
    return result


def normalize_cut_ranges(
    duration: float,
    cut_segments: list[Any],
) -> list[tuple[float, float]]:
    duration = _time(duration, "video duration")
    if duration <= 0:
        raise ValueError("video duration must be positive")
    if not isinstance(cut_segments, list):
        raise ValueError("cut_list.json must contain a segments array")

    ranges = []
    for segment in cut_segments:
        if not isinstance(segment, dict):
            raise ValueError("cut_list.json segments must be objects")
        action = segment.get("action")
        if action not in CUT_ACTIONS:
            raise ValueError(f"invalid cut action: {action}")
        if action != "cut":
            continue
        start = _time(segment.get("start"), "cut start")
        end = _time(segment.get("end"), "cut end")
        if start < 0 or end < start:
            raise ValueError(f"invalid cut range: {start}-{end}")
        start = min(start, duration)
        end = min(end, duration)
        if end > start:
            ranges.append((start, end))

    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def calculate_keep_intervals(
    duration: float,
    cut_segments: list[Any],
) -> list[tuple[float, float]]:
    duration = _time(duration, "video duration")
    cuts = normalize_cut_ranges(duration, cut_segments)
    keep = []
    cursor = 0.0
    for start, end in cuts:
        if start > cursor:
            keep.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        keep.append((cursor, duration))
    return keep


def collect_word_spans(
    transcript: Any,
    cut_segments: list[Any],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return sorted kept-word and cut-word time spans from a transcript."""
    if not isinstance(transcript, dict):
        return [], []
    cut_ids = {
        str(segment.get("id"))
        for segment in cut_segments
        if isinstance(segment, dict) and segment.get("action") == "cut"
    }
    kept: list[tuple[float, float]] = []
    cut: list[tuple[float, float]] = []
    for segment in transcript.get("segments") or []:
        if not isinstance(segment, dict):
            continue
        target = cut if str(segment.get("id")) in cut_ids else kept
        for word in segment.get("words") or []:
            if not isinstance(word, dict):
                continue
            try:
                start = float(word["start"])
                end = float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(start) and math.isfinite(end) and end > start:
                target.append((start, end))
    return sorted(kept), sorted(cut)


def snap_and_pad_keep_intervals(
    keep_intervals: list[tuple[float, float]],
    duration: float,
    kept_words: list[tuple[float, float]] | None = None,
    cut_words: list[tuple[float, float]] | None = None,
    pad_before: float = CUT_PAD_BEFORE_SECONDS,
    pad_after: float = CUT_PAD_AFTER_SECONDS,
    max_snap: float = MAX_WORD_SNAP_SECONDS,
    min_keep: float = MIN_KEEP_SECONDS,
) -> list[tuple[float, float]]:
    """Snap interval edges to nearby kept words, pad, and merge overlaps."""
    kept_words = kept_words or []
    cut_words = cut_words or []
    adjusted: list[tuple[float, float]] = []

    for start, end in keep_intervals:
        new_start, new_end = start, end

        if start > _EPS:
            for word_start, word_end in kept_words:
                if word_start < start - _EPS and start + _EPS < word_end:
                    if start - word_start <= max_snap:
                        new_start = word_start
                    break
            floor = max(
                (word_end for _, word_end in cut_words if word_end <= new_start + _EPS),
                default=0.0,
            )
            new_start = max(new_start - pad_before, floor, 0.0)

        if end < duration - _EPS:
            for word_start, word_end in kept_words:
                if word_start < end - _EPS and end + _EPS < word_end:
                    if word_end - end <= max_snap:
                        new_end = word_end
                    break
            ceiling = min(
                (word_start for word_start, _ in cut_words if word_start >= new_end - _EPS),
                default=duration,
            )
            new_end = min(new_end + pad_after, ceiling, duration)

        new_start = max(0.0, min(new_start, duration))
        new_end = max(0.0, min(new_end, duration))
        if new_end > new_start:
            adjusted.append((new_start, new_end))

    merged: list[tuple[float, float]] = []
    for start, end in sorted(adjusted):
        if merged and start <= merged[-1][1] + _EPS:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [(start, end) for start, end in merged if end - start >= min_keep]


def cut_ranges_from_keep(
    duration: float,
    keep_intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Return the removed intervals as the complement of kept intervals."""
    cuts = []
    cursor = 0.0
    for start, end in keep_intervals:
        if start > cursor + _EPS:
            cuts.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration - _EPS:
        cuts.append((cursor, duration))
    return cuts


def shift_caption_times(
    captions: list[Any],
    cut_ranges: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    shifted = []
    for segment in captions:
        if not isinstance(segment, dict):
            raise ValueError("enrichment segments must be objects")
        start = _time(segment.get("start"), "caption start")
        end = _time(segment.get("end"), "caption end")
        if start < 0 or end <= start:
            raise ValueError(f"invalid caption range: {start}-{end}")

        overlaps_cut = any(
            cut_start < end and start < cut_end
            for cut_start, cut_end in cut_ranges
        )
        if overlaps_cut:
            continue

        removed_before = sum(
            cut_end - cut_start
            for cut_start, cut_end in cut_ranges
            if cut_end <= start
        )
        shifted_segment = dict(segment)
        shifted_segment["start"] = start - removed_before
        shifted_segment["end"] = end - removed_before
        shifted.append(shifted_segment)
    return shifted


def select_approved_captions(
    enrichment_segments: list[Any],
    cut_ranges: list[tuple[float, float]],
    no_captions: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(enrichment_segments, list):
        raise ValueError("enrichment.json must contain a segments array")

    approved = []
    for segment in enrichment_segments:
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
        if status == "approved":
            text = caption.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"segment {segment.get('segment_id', '<unknown>')} "
                    "has an empty approved caption"
                )
            approved.append(segment)

    if no_captions:
        return []
    if not approved:
        raise ValueError(
            "No captions are approved; approve captions or use --no-captions"
        )

    visible = shift_caption_times(approved, cut_ranges)
    if not visible:
        raise ValueError("All approved captions fall within cut ranges")
    return visible


def _ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, fraction = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{fraction:02d}"


def _escape_ass_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")
    return text.replace("\n", r"\N")


def build_ass_document(
    captions: list[dict[str, Any]],
    font_name: str = "DejaVu Sans",
    font_size: int = 42,
) -> str:
    if not font_name.strip() or any(char in font_name for char in ",\r\n"):
        raise ValueError("font name must be non-empty and cannot contain commas")
    if font_size <= 0:
        raise ValueError("font size must be positive")

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font_name},{font_size},&H00FFFFFF,&H000000FF,"
        "&H80000000,&H64000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,35,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text",
    ]
    for segment in captions:
        caption = segment["caption"]
        lines.append(
            "Dialogue: 0,"
            f"{_ass_time(float(segment['start']))},"
            f"{_ass_time(float(segment['end']))},"
            f"Default,,0,0,0,,{_escape_ass_text(caption['text'])}"
        )
    return "\n".join(lines) + "\n"


def build_filter_graph(
    keep_intervals: list[tuple[float, float]],
    ass_path: Path | None = None,
    total_duration: float | None = None,
    fade_seconds: float = AUDIO_FADE_SECONDS,
) -> tuple[str, str]:
    if not keep_intervals:
        raise ValueError("cut list removes the entire video")

    filters = []
    for index, (start, end) in enumerate(keep_intervals):
        filters.append(
            f"[0:v]trim=start={start:.6f}:end={end:.6f},"
            f"setpts=PTS-STARTPTS[v{index}]"
        )
        audio = (
            f"[0:a]atrim=start={start:.6f}:end={end:.6f},"
            "asetpts=PTS-STARTPTS"
        )
        fade = min(fade_seconds, (end - start) / 2)
        if fade > 0:
            if start > _EPS:
                audio += f",afade=t=in:st=0:d={fade:.3f}"
            if total_duration is None or end < total_duration - 0.001:
                audio += f",afade=t=out:st={end - start - fade:.6f}:d={fade:.3f}"
        filters.append(f"{audio}[a{index}]")

    concat_inputs = "".join(
        f"[v{index}][a{index}]" for index in range(len(keep_intervals))
    )
    filters.append(
        f"{concat_inputs}concat=n={len(keep_intervals)}:v=1:a=1[vout][aout]"
    )
    video_output = "[vout]"
    if ass_path is not None:
        filters.append(
            f"[vout]ass=filename={ass_path.as_posix()}[vbaked]"
        )
        video_output = "[vbaked]"
    return ";".join(filters), video_output


def export_video(
    video: Path,
    cut_list: dict[str, Any],
    enrichment: dict[str, Any],
    output: Path,
    ass_output: Path | None = None,
    burn_in: bool = False,
    no_captions: bool = False,
    font_name: str = "DejaVu Sans",
    font_size: int = 42,
    transcript: dict[str, Any] | None = None,
    snap_cuts: bool = True,
) -> tuple[list[tuple[float, float]], list[dict[str, Any]]]:
    if no_captions and burn_in:
        raise ValueError("--burn-in cannot be combined with --no-captions")
    if not video.is_file():
        raise ValueError(f"video file not found: {video}")
    if not isinstance(cut_list, dict) or not isinstance(enrichment, dict):
        raise ValueError("cut list and enrichment must be JSON objects")
    cut_segments = cut_list.get("segments")
    enrichment_segments = enrichment.get("segments")
    if not isinstance(cut_segments, list):
        raise ValueError("cut_list.json must contain a segments array")

    duration = get_video_duration(video)
    keep_intervals = calculate_keep_intervals(duration, cut_segments)
    if not keep_intervals:
        raise ValueError("cut list removes the entire video")
    if snap_cuts:
        kept_words, cut_words = collect_word_spans(transcript, cut_segments)
        keep_intervals = snap_and_pad_keep_intervals(
            keep_intervals,
            duration,
            kept_words,
            cut_words,
        )
        if not keep_intervals:
            raise ValueError("cut list removes the entire video")
    cut_ranges = cut_ranges_from_keep(duration, keep_intervals)

    captions = select_approved_captions(
        enrichment_segments,
        cut_ranges,
        no_captions=no_captions,
    )
    ass_content = build_ass_document(captions, font_name, font_size)
    output = output.expanduser()
    ass_output = (ass_output or output.with_suffix(".ass")).expanduser()
    if output.resolve() == video.resolve():
        raise ValueError("output video must not overwrite the source video")
    if output.resolve() == ass_output.resolve():
        raise ValueError("ASS sidecar path must differ from output video path")
    if ass_output.suffix.lower() != ".ass":
        raise ValueError("ASS sidecar output must have a .ass extension")

    output.parent.mkdir(parents=True, exist_ok=True)
    ass_output.parent.mkdir(parents=True, exist_ok=True)
    ass_output.write_text(ass_content, encoding="utf-8")

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="avpipe_") as temporary_dir:
        temporary_ass = None
        if burn_in:
            temporary_ass = Path(temporary_dir) / "captions.ass"
            temporary_ass.write_text(ass_content, encoding="utf-8")
        filter_graph, video_label = build_filter_graph(
            keep_intervals,
            ass_path=temporary_ass,
            total_duration=duration,
        )
        command = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            str(video),
            "-filter_complex",
            filter_graph,
            "-map",
            video_label,
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output),
        ]
        subprocess.run(command, check=True)
    return keep_intervals, captions


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cut a video and export approved Arabic captions."
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--cut-list", default="cut_list.json")
    parser.add_argument("--enrichment", default="enrichment.json")
    parser.add_argument("--output", default="exported.mp4")
    parser.add_argument("--ass-output")
    parser.add_argument("--burn-in", action="store_true")
    parser.add_argument("--no-captions", action="store_true")
    parser.add_argument("--font-name", default="DejaVu Sans")
    parser.add_argument("--font-size", type=int, default=42)
    parser.add_argument("--transcript", default="transcript_final.json")
    parser.add_argument(
        "--no-snap",
        action="store_true",
        help="disable word snapping and padding (old behaviour)",
    )
    args = parser.parse_args()

    try:
        cut_list = _read_json(Path(args.cut_list))
        enrichment = _read_json(Path(args.enrichment))
        if not isinstance(cut_list, dict):
            raise ValueError("cut_list.json must contain a JSON object")
        if not isinstance(enrichment, dict):
            raise ValueError("enrichment.json must contain a JSON object")
        transcript_path = Path(args.transcript)
        transcript = _read_json(transcript_path) if transcript_path.is_file() else None
        intervals, captions = export_video(
            Path(args.video),
            cut_list,
            enrichment,
            Path(args.output),
            Path(args.ass_output) if args.ass_output else None,
            burn_in=args.burn_in,
            no_captions=args.no_captions,
            font_name=args.font_name,
            font_size=args.font_size,
            transcript=transcript,
            snap_cuts=not args.no_snap,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))

    print(
        f"Exported {args.output}: {len(intervals)} kept intervals, "
        f"{len(captions)} captions"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
