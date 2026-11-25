import argparse
import json
import shutil
import subprocess
from pathlib import Path


MODEL_ID = "CohereLabs/cohere-transcribe-arabic-07-2026"
INPUT_VIDEO = "4.mp4"
INPUT_TRANSCRIPT = "transcript.json"
OUTPUT_TRANSCRIPT = "transcript_cohere.json"
PARTIAL_OUTPUT_TRANSCRIPT = "transcript_cohere_partial.json"
CACHE_FILE = "cohere_cache.json"
TEMP_DIR = ".cohere_segments"


def check_setup(video_path: Path, transcript_path: Path) -> int:
    missing = []
    for module_name in (
        "torch",
        "transformers",
        "huggingface_hub",
        "soundfile",
        "librosa",
        "sentencepiece",
        "google.protobuf",
        "accelerate",
    ):
        try:
            __import__(module_name)
        except ImportError:
            missing.append(module_name)
    try:
        from transformers.audio_utils import load_audio  # noqa: F401
    except ImportError:
        missing.append("transformers.audio_utils.load_audio")

    required_files = [str(transcript_path), str(video_path), "evaluate.py"]
    missing_files = [path for path in required_files if not Path(path).is_file()]
    missing.extend(f"file:{path}" for path in missing_files)
    if shutil.which("ffmpeg") is None:
        missing.append("binary:ffmpeg")

    if missing:
        print("CHECK FAILED: " + ", ".join(missing), flush=True)
        return 1
    print("CHECK OK: imports and required files are present", flush=True)
    print("CHECK OK: model was not loaded", flush=True)
    return 0


def extract_segment(video: Path, output: Path, start: float, end: float) -> None:
    padded_start = max(0.0, start - 0.2)
    padded_end = end + 0.2
    duration = padded_end - padded_start
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{padded_start:.3f}",
            "-i",
            str(video),
            "-t",
            f"{duration:.3f}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-y",
            str(output),
        ],
        check=True,
    )


def load_cache(cache_path: Path) -> dict:
    if not cache_path.is_file():
        return {}
    with cache_path.open("r", encoding="utf-8") as cache_file:
        return json.load(cache_file)


def save_cache(cache: dict, cache_path: Path) -> None:
    with cache_path.open("w", encoding="utf-8") as cache_file:
        json.dump(cache, cache_file, ensure_ascii=False, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only-after", type=float, default=None, metavar="SECONDS")
    parser.add_argument("--video", default=INPUT_VIDEO)
    parser.add_argument("--transcript", default=INPUT_TRANSCRIPT)
    parser.add_argument("--output")
    parser.add_argument("--cache", default=CACHE_FILE)
    args = parser.parse_args()
    video = Path(args.video)
    transcript_path = Path(args.transcript)
    cache_path = Path(args.cache)
    if args.check:
        return check_setup(video, transcript_path)

    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    from transformers.audio_utils import load_audio

    source = json.loads(transcript_path.read_text(encoding="utf-8"))
    cache = load_cache(cache_path)
    segments = source["segments"]
    selected_segments = [
        (index, segment)
        for index, segment in enumerate(segments)
        if args.only_after is None or float(segment["start"]) >= args.only_after
    ]

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = CohereAsrForConditionalGeneration.from_pretrained(MODEL_ID)
    model.to("cpu")
    model.eval()

    output_segments = []
    temp_dir = Path(TEMP_DIR) if video == Path(INPUT_VIDEO) else Path(
        f".{video.stem}_cohere_segments"
    )
    temp_dir.mkdir(exist_ok=True)

    try:
        for selected_number, (index, segment) in enumerate(selected_segments, 1):
            start = float(segment["start"])
            end = float(segment["end"])
            whisper_text = segment["text"].strip()
            duration = end - start

            if duration < 0.4:
                cohere_text = whisper_text
                cache_key = str(index)
            else:
                cache_key = str(index)
                if cache_key in cache:
                    cohere_text = str(cache[cache_key]).strip()
                else:
                    wav_path = temp_dir / f"{index:04d}.wav"
                    extract_segment(video, wav_path, start, end)
                    audio = load_audio(str(wav_path), sampling_rate=16000)
                    inputs = processor(
                        audio,
                        sampling_rate=16000,
                        return_tensors="pt",
                        language="ar",
                    )
                    inputs.to(model.device, dtype=model.dtype)
                    with torch.inference_mode():
                        outputs = model.generate(**inputs, max_new_tokens=256)
                    decoded = processor.decode(
                        outputs,
                        skip_special_tokens=True,
                    )
                    if isinstance(decoded, list):
                        cohere_text = str(decoded[0]).strip() if decoded else ""
                    else:
                        cohere_text = str(decoded).strip()
                    if not cohere_text:
                        cohere_text = whisper_text
                    cache[cache_key] = cohere_text
                    save_cache(cache, cache_path)

                if not cohere_text:
                    cohere_text = whisper_text

            output_segments.append(
                {
                    "start": start,
                    "end": end,
                    "text": cohere_text,
                    "whisper_text": whisper_text,
                }
            )
            print(
                f"Progress: {selected_number}/{len(selected_segments)} "
                f"start={start:.2f} text={cohere_text}",
                flush=True,
            )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    output = {
        "source": source["source"],
        "model": MODEL_ID,
        "language": "ar",
        "segments": output_segments,
    }
    output_path = args.output or (
        PARTIAL_OUTPUT_TRANSCRIPT
        if args.only_after is not None
        else OUTPUT_TRANSCRIPT
    )
    Path(output_path).write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Done: wrote {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
