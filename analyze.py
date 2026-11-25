import argparse
import json
import re
from pathlib import Path
from video_utils import get_video_duration


LONG_SILENCE_SECONDS = 1.2
SHORT_NOISE_SECONDS = 0.7
FILLER_WORDS = {
    "اه",
    "آه",
    "أه",
    "مم",
    "ممم",
    "يعني",
    "يعنييي",
    "أمم",
    "امم",
    "اممم",
    "هه",
}
HALLUCINATION_PHRASES = (
    "اشتركوا في القناة",
    "لا تنسوا الاشتراك",
    "شكرا للمشاهدة",
    "شكرا على المشاهدة",
    "ترجمة نانسي قنقر",
)
PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_words(text: str) -> list[str]:
    text = re.sub(r"[\u0610-\u061a\u064b-\u065f\u0670]", "", text)
    text = text.replace("\u0640", "")
    text = re.sub(r"[أإآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = " ".join(PUNCTUATION.sub(" ", text).split())
    return text.split()


def contains_hallucination(words: list[str]) -> bool:
    matches = []
    for phrase in HALLUCINATION_PHRASES:
        phrase_words = normalize_words(phrase)
        phrase_length = len(phrase_words)
        if any(
            words[index:index + phrase_length] == phrase_words
            for index in range(len(words) - phrase_length + 1)
        ):
            matches.append((index if False else 0, phrase_length))
    return bool(matches)


def hallucination_result(words: list[str]) -> dict | None:
    for phrase in HALLUCINATION_PHRASES:
        phrase_words = normalize_words(phrase)
        phrase_length = len(phrase_words)
        for index in range(len(words) - phrase_length + 1):
            if words[index:index + phrase_length] == phrase_words:
                remaining = len(words) - phrase_length
                if len(words) <= phrase_length + 1:
                    return {"action": "cut", "reason": "hallucination", "confidence": 0.95}
                if remaining <= 2:
                    return {"action": "review", "reason": "hallucination", "confidence": 0.6}
    return None


def check_setup(input_path: Path) -> int:
    if not input_path.is_file():
        print(f"CHECK FAILED: input file not found: {input_path}", flush=True)
        return 1
    try:
        json.loads(input_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        print(f"CHECK FAILED: invalid input JSON: {error}", flush=True)
        return 1
    print("CHECK OK: plain-Python analyzer and input JSON are valid", flush=True)
    return 0


def classify_segment(segment: dict) -> dict:
    start = float(segment["start"])
    end = float(segment["end"])
    text = str(segment.get("text", "")).strip()
    words = normalize_words(text)
    duration = max(0.0, end - start)
    segment_id = str(segment.get("id", ""))
    cleaned_chars = len("".join(normalize_words(text)))

    if words and set(words).issubset(FILLER_WORDS):
        action = "cut"
        reason = "filler"
        confidence = 0.9
    else:
        hallucination = hallucination_result(words)
        if hallucination:
            action = hallucination["action"]
            reason = hallucination["reason"]
            confidence = hallucination["confidence"]
        elif duration < SHORT_NOISE_SECONDS and cleaned_chars < 4:
            action = "cut"
            reason = "short_noise"
            confidence = 0.8
        elif segment.get("review_required") is True:
            action = "review"
            reason = "transcription_uncertain"
            confidence = 0.5
        else:
            action = "keep"
            reason = "speech"
            confidence = 0.85

    return {
        "id": segment_id,
        "start": start,
        "end": end,
        "duration": round(max(0.0, end - start), 2),
        "text": text,
        "action": action,
        "reason": reason,
        "confidence": confidence,
        "review_required": bool(segment.get("review_required")),
    }


def analyze(data: dict, duration: float | None = None) -> dict:
    source_segments = sorted(
        (
            segment
            for segment in data.get("segments", [])
            if float(segment.get("end", 0)) > float(segment.get("start", 0))
        ),
        key=lambda segment: float(segment["start"]),
    )

    output_segments = []
    previous_end = None
    silence_number = 1

    for segment in source_segments:
        segment_id = str(segment.get("id", ""))
        start = max(0.0, float(segment["start"]))
        end = max(start, float(segment["end"]))
        if duration is not None:
            start = min(start, duration)
            end = min(end, duration)
        start = min(round(start, 3), duration) if duration is not None else round(start, 3)
        end = min(round(end, 3), duration) if duration is not None else round(end, 3)
        if end <= start:
            continue

        if previous_end is not None and start > previous_end:
            gap = round(start - previous_end, 3)
            if gap > LONG_SILENCE_SECONDS:
                output_segments.append({
                    "id": f"silence_{silence_number:03d}",
                    "start": previous_end,
                    "end": start,
                    "duration": round(max(0.0, start - previous_end), 2),
                    "text": "",
                    "action": "cut",
                    "reason": "long silence",
                    "confidence": 0.95,
                    "review_required": False,
                })
                silence_number += 1

        classified = classify_segment({
            "id": segment_id,
            "start": start,
            "end": end,
            "text": segment.get("text", ""),
            "review_required": segment.get("review_required", False),
        })
        if output_segments and classified["start"] < output_segments[-1]["end"]:
            classified["start"] = output_segments[-1]["end"]
        if classified["start"] < classified["end"]:
            output_segments.append(classified)
        previous_end = max(previous_end or end, end)

    source = str(data.get("source", "") or "4.mp4")
    source = Path(source).name
    if duration is None:
        duration = round(
            max((float(segment["end"]) for segment in output_segments), default=0.0),
            2,
        )
    else:
        duration = round(duration, 2)
    keep_duration = round(
        sum(float(segment["duration"]) for segment in output_segments if segment["action"] == "keep"),
        2,
    )
    cut_duration = round(
        sum(float(segment["duration"]) for segment in output_segments if segment["action"] == "cut"),
        2,
    )
    summary = {
        "total_segments": len(output_segments),
        "keep": sum(segment["action"] == "keep" for segment in output_segments),
        "cut": sum(segment["action"] == "cut" for segment in output_segments),
        "review": sum(segment["action"] == "review" for segment in output_segments),
        "original_duration": duration,
        "estimated_kept_duration": keep_duration,
        "estimated_cut_duration": cut_duration,
    }
    return {
        "version": 2,
        "source": source,
        "summary": summary,
        "segments": output_segments,
    }


def print_summary(result: dict) -> None:
    summary = result["summary"]
    print(
        f"Summary: keep={summary['keep']} cut={summary['cut']} "
        f"review={summary['review']} "
        f"total_seconds_cut={summary['estimated_cut_duration']:.2f}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="transcript.json")
    parser.add_argument("--video")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    input_path = Path(args.input)

    if args.check:
        return check_setup(input_path)

    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        print(f"Error: cannot read input JSON: {error}", flush=True)
        return 1

    video_path = Path(args.video or str(data.get("source", "")))
    duration = None
    if video_path.is_file():
        from video_utils import get_video_duration

        duration = get_video_duration(video_path)
    result = analyze(data, duration=duration)
    Path("cut_list.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
