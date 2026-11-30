import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from faster_whisper import WhisperModel

from video_utils import get_video_duration


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", default="video.mp4")
    parser.add_argument("model", nargs="?", default="large-v3")
    parser.add_argument("output", nargs="?", default="transcript.json")
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable voice activity detection.",
    )
    parser.add_argument(
        "--clean-vocals",
        action="store_true",
        help="Separate vocals with Demucs and filter them with FFmpeg first.",
    )
    return parser.parse_args(argv)


def prepare_clean_vocals(video, temporary_directory):
    output_directory = Path(temporary_directory) / "demucs"
    subprocess.run(
        [
            "demucs",
            "-n",
            "htdemucs",
            "--two-stems=vocals",
            "-o",
            str(output_directory),
            str(video),
        ],
        check=True,
    )

    vocals_path = output_directory / "htdemucs" / Path(video).stem / "vocals.wav"
    if not vocals_path.is_file():
        raise FileNotFoundError(f"Demucs did not create the vocals stem: {vocals_path}")

    cleaned_path = Path(temporary_directory) / "vocals_clean.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "warning",
            "-n",
            "-i",
            str(vocals_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-af",
            "highpass=f=80,lowpass=f=8000,loudnorm",
            "-c:a",
            "pcm_s16le",
            str(cleaned_path),
        ],
        check=True,
    )
    return cleaned_path


def transcribe(video, audio_input, model_name, output_path, no_vad):
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        str(audio_input),
        language="ar",
        vad_filter=not no_vad,
        beam_size=5,
        condition_on_previous_text=False,
        word_timestamps=True,
    )

    out = {
        "source": str(video),
        "model": model_name,
        "language": info.language,
        "segments": [],
    }
    duration = get_video_duration(video)
    for segment in segments:
        start = max(0.0, min(float(segment.start), duration))
        end = max(start, min(float(segment.end), duration))
        if end <= start:
            continue
        words = []
        for word in segment.words or []:
            word_start = max(0.0, min(float(word.start), duration))
            word_end = max(word_start, min(float(word.end), duration))
            if word_end <= word_start:
                continue
            words.append(
                {
                    "start": round(word_start, 3),
                    "end": round(word_end, 3),
                    "word": word.word.strip(),
                    "probability": round(float(word.probability), 3),
                }
            )
        out["segments"].append(
            {
                "start": start,
                "end": end,
                "text": segment.text.strip(),
                "words": words,
            }
        )

    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(out, output_file, ensure_ascii=False, indent=2)

    print(
        f"Done: {len(out['segments'])} segments, "
        f"model={model_name}, output={output_path}"
    )


def main(argv=None):
    args = parse_args(argv)
    if args.clean_vocals:
        with tempfile.TemporaryDirectory(
            dir="/tmp",
            prefix="transcribe-clean-vocals-",
        ) as temporary_directory:
            audio_input = prepare_clean_vocals(args.video, temporary_directory)
            transcribe(
                args.video,
                audio_input,
                args.model,
                args.output,
                args.no_vad,
            )
    else:
        transcribe(
            args.video,
            args.video,
            args.model,
            args.output,
            args.no_vad,
        )


if __name__ == "__main__":
    main()
