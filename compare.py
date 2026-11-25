import json
from pathlib import Path

import jiwer

from evaluate import normalize


def load_segment_text(path: str) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["segments"]


def join_segments(segments: list) -> str:
    return " ".join(
        segment["text"]
        for segment in segments
        if float(segment["start"]) < 62.5
    )


def main() -> None:
    reference = normalize(Path("reference.txt").read_text(encoding="utf-8"))
    whisper_segments = load_segment_text("transcript.json")
    full_cohere = Path("transcript_cohere.json")
    partial_cohere = Path("transcript_cohere_partial.json")
    if full_cohere.is_file():
        cohere_segments = load_segment_text(str(full_cohere))
        cohere_label = "Cohere"
    elif partial_cohere.is_file():
        cohere_segments = load_segment_text(str(partial_cohere))
        cohere_label = "Cohere partial"
    else:
        print(
            "WER/CER skipped: neither transcript_cohere.json "
            "nor transcript_cohere_partial.json exists.",
            flush=True,
        )
        return

    if full_cohere.is_file():
        whisper_text = normalize(join_segments(whisper_segments))
        cohere_text = normalize(join_segments(cohere_segments))
        print(f"Whisper WER: {jiwer.wer(reference, whisper_text):.4f}")
        print(f"Whisper CER: {jiwer.cer(reference, whisper_text):.4f}")
        print(f"Cohere WER: {jiwer.wer(reference, cohere_text):.4f}")
        print(f"Cohere CER: {jiwer.cer(reference, cohere_text):.4f}")
    else:
        print(
            "WER/CER skipped: a partial Cohere transcript is incomplete.",
            flush=True,
        )

    print("Post-62.5s side-by-side:")
    whisper_post = {
        (float(segment["start"]), float(segment["end"])): segment["text"]
        for segment in whisper_segments
        if float(segment["start"]) >= 62.5
    }
    cohere_post = {
        (float(segment["start"]), float(segment["end"])): segment["text"]
        for segment in cohere_segments
        if float(segment["start"]) >= 62.5
    }
    for timing in sorted(set(whisper_post) | set(cohere_post)):
        start, end = timing
        print(
            f"{start:.2f}-{end:.2f}s | "
            f"Whisper: {whisper_post.get(timing, '')} | "
            f"Cohere: {cohere_post.get(timing, '')}"
        )


if __name__ == "__main__":
    main()
