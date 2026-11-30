import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import re
from video_utils import get_video_duration


TEXT_BACKEND = os.getenv("TEXT_BACKEND", "cohere_local")
FINAL_TRANSCRIPT = Path("transcript_final.json")
MERGE_STATE = Path("transcript_final.merge_state.json")
CUT_LIST = Path("cut_list.json")
VISUAL_PLAN = Path("visual_plan.json")
ENRICHMENT = Path("enrichment.json")
CORRECTIONS = Path("corrections.json")


def output_is_newer(output: Path, input_paths: list[Path]) -> bool:
    if not output.is_file() or not all(path.is_file() for path in input_paths):
        return False
    return all(output.stat().st_mtime >= path.stat().st_mtime for path in input_paths)


def merge_state_matches(expected: dict) -> bool:
    try:
        state = json.loads(MERGE_STATE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return state == expected


def run_stage(command: list[str]) -> None:
    subprocess.run(command, check=True)


def run_check(video: Path | None) -> int:
    missing = [
        name
        for name in (
            "transcribe.py",
            "transcribe_cohere.py",
            "merge_transcripts.py",
            "analyze.py",
            "visual_plan.py",
            "enrich.py",
            "review.py",
            "export.py",
            "video_utils.py",
        )
        if not Path(name).is_file()
    ]
    for module_name in (
        "faster_whisper",
        "torch",
        "transformers",
        "huggingface_hub",
    ):
        try:
            __import__(module_name)
        except ImportError:
            missing.append(f"module:{module_name}")
    if video is not None and not video.is_file():
        missing.append(f"file:{video}")
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            missing.append(f"binary:{binary}")

    if missing:
        print("[check] FAIL: " + ", ".join(missing), flush=True)
        return 1

    if video is not None:
        if not FINAL_TRANSCRIPT.is_file():
            print("[check] FAIL: transcript_final.json is missing", flush=True)
            return 1
        if not CUT_LIST.is_file():
            print("[check] FAIL: cut_list.json is missing", flush=True)
            return 1
        try:
            final = json.loads(FINAL_TRANSCRIPT.read_text(encoding="utf-8"))
            cut = json.loads(CUT_LIST.read_text(encoding="utf-8"))
            duration = get_video_duration(video)
        except (json.JSONDecodeError, OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"[check] FAIL: invalid JSON or video duration: {error}", flush=True)
            return 1

        final_segments = final.get("segments")
        if not isinstance(final_segments, list):
            print("[check] FAIL: transcript_final.json segments must be a list", flush=True)
            return 1

        final_ids = set()
        for index, segment in enumerate(final_segments, 1):
            segment_id = segment.get("id")
            expected_id = f"seg_{index:03d}"
            if segment_id != expected_id:
                print(
                    f"[check] FAIL: segment ID mismatch at index {index}: "
                    f"expected {expected_id}, got {segment_id}",
                    flush=True,
                )
                return 1
            if segment_id in final_ids:
                print(f"[check] FAIL: duplicate segment ID {segment_id}", flush=True)
                return 1
            final_ids.add(segment_id)
            start = float(segment.get("start", -1))
            end = float(segment.get("end", -1))
            duration_value = round(max(0.0, end - start), 2)
            if round(float(segment.get("duration", -1)), 2) != duration_value:
                print(f"[check] FAIL: {segment_id} duration does not equal end - start", flush=True)
                return 1
            for required_key in (
                "text",
                "whisper_text",
                "cohere_text",
                "text_source",
                "text_similarity",
                "review_required",
                "review_reason",
            ):
                if required_key not in segment:
                    print(f"[check] FAIL: {segment_id} missing {required_key}", flush=True)
                    return 1
            if start < 0 or end < start:
                print(f"[check] FAIL: invalid start/end in {segment_id}", flush=True)
                return 1
            if end > duration + 0.01:
                print(
                    f"[check] FAIL: {segment_id} end {end:.2f}s exceeds "
                    f"video duration {duration:.2f}s",
                    flush=True,
                )
                return 1

        cut_segments = cut.get("segments")
        summary = cut.get("summary")
        if cut.get("version") != 2 or not isinstance(cut_segments, list) or not isinstance(summary, dict):
            print(
                "[check] FAIL: cut_list.json must use version 2 with summary and segments",
                flush=True,
            )
            return 1

        valid_actions = {"keep", "cut", "review"}
        cut_ids = set()
        for segment in cut_segments:
            segment_id = segment.get("id")
            if not segment_id or segment_id in cut_ids:
                print("[check] FAIL: cut_list.json contains missing or duplicate IDs", flush=True)
                return 1
            cut_ids.add(segment_id)
            if segment.get("action") not in valid_actions:
                print(
                    f"[check] FAIL: invalid action {segment.get('action')}",
                    flush=True,
                )
                return 1
            start = float(segment.get("start", -1))
            end = float(segment.get("end", -1))
            if start < 0 or end < start or end > duration + 0.01:
                print(f"[check] FAIL: invalid cut segment timing in {segment_id}", flush=True)
                return 1

        actual_keep = sum(segment["action"] == "keep" for segment in cut_segments)
        actual_cut = sum(segment["action"] == "cut" for segment in cut_segments)
        actual_review = sum(segment["action"] == "review" for segment in cut_segments)
        kept_duration = round(
            sum(float(segment.get("duration", 0)) for segment in cut_segments if segment["action"] == "keep"),
            2,
        )
        cut_duration = round(
            sum(float(segment.get("duration", 0)) for segment in cut_segments if segment["action"] == "cut"),
            2,
        )
        expected_summary = {
            "total_segments": len(cut_segments),
            "keep": actual_keep,
            "cut": actual_cut,
            "review": actual_review,
            "original_duration": round(duration, 2),
            "estimated_kept_duration": kept_duration,
            "estimated_cut_duration": cut_duration,
        }
        for key, expected in expected_summary.items():
            if summary.get(key) != expected:
                print(
                    f"[check] FAIL: summary {key} is {summary.get(key)}, expected {expected}",
                    flush=True,
                )
                return 1
    print("[check] OK: files and imports are available; model not loaded", flush=True)
    return 0


def transcript_paths(video: Path) -> tuple[Path, Path, Path]:
    stem = video.stem
    return (
        Path(f"transcript_{stem}_whisper.json"),
        Path(f"transcript_{stem}_cohere.json"),
        Path(f"cohere_cache_{stem}.json"),
    )


def run_whisper(video: Path, output: Path) -> None:
    print("[whisper] start", flush=True)
    if output_is_newer(output, [video]):
        print(f"[whisper] done (skipped: {output} is newer)", flush=True)
        return
    run_stage([
        sys.executable,
        "transcribe.py",
        str(video),
        "large-v3",
        str(output),
    ])
    print("[whisper] done", flush=True)


def run_cohere(video: Path, whisper: Path, output: Path, cache: Path) -> None:
    print("[cohere] start", flush=True)
    if output_is_newer(output, [video, whisper]):
        print(f"[cohere] done (skipped: {output} is newer)", flush=True)
        return
    run_stage([
        sys.executable,
        "-u",
        "transcribe_cohere.py",
        "--video",
        str(video),
        "--transcript",
        str(whisper),
        "--output",
        str(output),
        "--cache",
        str(cache),
    ])
    print("[cohere] done", flush=True)


def run_merge(
    video: Path,
    whisper: Path,
    cohere: Path,
    text_source: str,
    force: bool = False,
    lm: str = "off",
    lm_model: Path = Path("lm_model.json"),
    whisper_nbest: Path | None = None,
) -> None:
    print("[merge] start", flush=True)
    merge_state = {
        "version": 1,
        "video": str(video.resolve()),
        "whisper": str(whisper.resolve()),
        "cohere": str(cohere.resolve()) if text_source == "cohere" else None,
        "corrections": str(CORRECTIONS.resolve()),
        "text_source": text_source,
        "lm": lm,
        "lm_model": str(lm_model.resolve()) if lm == "on" else None,
        "whisper_nbest": (
            str(whisper_nbest.resolve())
            if lm == "on" and whisper_nbest is not None
            else None
        ),
    }
    merge_inputs = [video, whisper]
    if text_source == "cohere" and cohere.is_file():
        merge_inputs.append(cohere)
    if CORRECTIONS.is_file():
        merge_inputs.append(CORRECTIONS)
    if lm == "on":
        merge_inputs.append(lm_model)
        if whisper_nbest is not None:
            merge_inputs.append(whisper_nbest)
    if (
        not force
        and merge_state_matches(merge_state)
        and output_is_newer(FINAL_TRANSCRIPT, merge_inputs)
    ):
        print("[merge] done (skipped: transcript_final.json is newer)", flush=True)
        return
    command = [
        sys.executable,
        "merge_transcripts.py",
        "--video",
        str(video),
        "--whisper",
        str(whisper),
        "--cohere",
        str(cohere),
        "--corrections",
        str(CORRECTIONS),
        "--output",
        str(FINAL_TRANSCRIPT),
        "--text-source",
        text_source,
        "--lm",
        lm,
    ]
    if lm == "on":
        command.extend(["--lm-model", str(lm_model)])
        if whisper_nbest is not None:
            command.extend(["--whisper-nbest", str(whisper_nbest)])
    run_stage(command)
    MERGE_STATE.write_text(
        json.dumps(merge_state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("[merge] done", flush=True)


def run_analyze(video: Path, force: bool = False) -> None:
    print("[analyze] start", flush=True)
    if not force and output_is_newer(CUT_LIST, [FINAL_TRANSCRIPT]):
        print("[analyze] done (skipped: cut_list.json is newer)", flush=True)
        return
    run_stage([
        sys.executable,
        "analyze.py",
        "--input",
        str(FINAL_TRANSCRIPT),
        "--video",
        str(video),
    ])
    print("[analyze] done", flush=True)


def run_visual_plan() -> None:
    if output_is_newer(VISUAL_PLAN, [FINAL_TRANSCRIPT, CUT_LIST]):
        print(f"[5/7] Visual Planning skipped: {VISUAL_PLAN} is current", flush=True)
        return
    print("[5/7] Visual Planning...", flush=True)
    run_stage([
        sys.executable,
        "visual_plan.py",
        "--transcript",
        str(FINAL_TRANSCRIPT),
        "--cut-list",
        str(CUT_LIST),
        "--output",
        str(VISUAL_PLAN),
    ])
    print(f"[5/7] Visual Planning complete: {VISUAL_PLAN}", flush=True)


def run_enrichment() -> None:
    if output_is_newer(ENRICHMENT, [VISUAL_PLAN, FINAL_TRANSCRIPT, CUT_LIST]):
        print(f"[6/7] Enrichment skipped: {ENRICHMENT} is current", flush=True)
        return
    print("[6/7] Enrichment...", flush=True)
    run_stage([
        sys.executable,
        "enrich.py",
        "--transcript",
        str(FINAL_TRANSCRIPT),
        "--visual-plan",
        str(VISUAL_PLAN),
        "--output",
        str(ENRICHMENT),
    ])
    print(f"[6/7] Enrichment complete: {ENRICHMENT}", flush=True)


def run_export(
    video: Path,
    output: Path,
    burn_in: bool = False,
    no_captions: bool = False,
) -> None:
    print("[7/7] Export...", flush=True)
    command = [
        sys.executable,
        "export.py",
        "--video",
        str(video),
        "--cut-list",
        str(CUT_LIST),
        "--enrichment",
        str(ENRICHMENT),
        "--output",
        str(output),
    ]
    if burn_in:
        command.append("--burn-in")
    if no_captions:
        command.append("--no-captions")
    try:
        run_stage(command)
    except subprocess.CalledProcessError as error:
        print("[7/7] Export failed; see the error above.", file=sys.stderr, flush=True)
        raise SystemExit(error.returncode) from error


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?")
    parser.add_argument(
        "--text-source",
        choices=("cohere", "whisper"),
        default="cohere",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--export-output", default="exported.mp4")
    parser.add_argument("--lm", choices=("on", "off"), default="off")
    parser.add_argument("--lm-model", type=Path, default=Path("lm_model.json"))
    parser.add_argument("--whisper-nbest", type=Path)
    export_options = parser.add_mutually_exclusive_group()
    export_options.add_argument("--burn-in", action="store_true")
    export_options.add_argument("--no-captions", action="store_true")
    args = parser.parse_args()
    if args.whisper_nbest is not None and args.lm != "on":
        parser.error("--whisper-nbest requires --lm on")

    video = Path(args.video) if args.video else None
    if args.check:
        return run_check(video)
    if video is None:
        parser.error("VIDEO is required")
    if not video.is_file():
        print(f"Error: video file not found: {video}", flush=True)
        return 1
    if args.text_source == "cohere" and TEXT_BACKEND != "cohere_local":
        print(f"Error: unsupported TEXT_BACKEND: {TEXT_BACKEND}", flush=True)
        return 1

    whisper, cohere, cache = transcript_paths(video)
    if args.merge_only:
        if not whisper.is_file():
            print(f"Error: Whisper transcript not found: {whisper}", flush=True)
            return 1
        run_merge(
            video,
            whisper,
            cohere,
            args.text_source,
            force=True,
            lm=args.lm,
            lm_model=args.lm_model,
            whisper_nbest=args.whisper_nbest,
        )
        run_analyze(video, force=True)
        run_visual_plan()
        run_enrichment()
        run_export(
            video,
            Path(args.export_output),
            burn_in=args.burn_in,
            no_captions=args.no_captions,
        )
        return 0

    run_whisper(video, whisper)
    if args.text_source == "cohere":
        run_cohere(video, whisper, cohere, cache)
    run_merge(
        video,
        whisper,
        cohere,
        args.text_source,
        lm=args.lm,
        lm_model=args.lm_model,
        whisper_nbest=args.whisper_nbest,
    )
    run_analyze(video)
    run_visual_plan()
    run_enrichment()
    run_export(
        video,
        Path(args.export_output),
        burn_in=args.burn_in,
        no_captions=args.no_captions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
