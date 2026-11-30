import argparse
import json
import difflib
import math
import re
from pathlib import Path

from analyze import normalize_words
from language_model import score_text
from video_utils import get_video_duration


DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670]")
PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)
PLACEHOLDERS = {
    "undefined",
    "null",
    "nan",
    "loading",
    "error",
    "placeholder",
    "none",
    "اشتركوا في القناة",
}
FILLER_WORDS = {"اه", "آه", "أه", "مم", "ممم", "يعني", "يعنييي", "أمم", "امم", "اممم", "هه"}
HALLUCINATION_PHRASES = (
    "اشتركوا في القناة",
    "لا تنسوا الاشتراك",
    "شكرا للمشاهدة",
    "شكرا على المشاهدة",
    "ترجمة نانسي قنقر",
)


def normalize_for_comparison(text: str) -> str:
    text = DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = PUNCTUATION.sub(" ", text)
    return " ".join(text.split())


def is_clean_cohere_text(text: str) -> bool:
    cleaned = normalize_for_comparison(text).strip()
    if len(cleaned) < 3:
        return False
    return cleaned.lower() not in PLACEHOLDERS


def has_possible_transcription_error(text: str) -> bool:
    words = normalize_for_comparison(text).split()
    if not words:
        return False
    for index in range(len(words) - 3):
        window = [word.lower() for word in words[index:index + 4]]
        if len(set(window)) == 1:
            return True
    return any(
        len(word) >= 4
        and not any("\u0600" <= char <= "\u06ff" for char in word)
        for word in words
    )


def is_filler(text: str) -> bool:
    words = normalize_for_comparison(text).split()
    return bool(words) and set(words).issubset(FILLER_WORDS)


def is_hallucination(text: str) -> bool:
    words = normalize_for_comparison(text).split()
    for phrase in HALLUCINATION_PHRASES:
        phrase_words = normalize_for_comparison(phrase).split()
        length = len(phrase_words)
        if any(
            words[index:index + length] == phrase_words
            for index in range(len(words) - length + 1)
        ):
            return True
    return False


def _read_text_corrections(corrections_path: Path | None) -> list[dict] | None:
    if corrections_path is None or not corrections_path.is_file():
        return None
    try:
        corrections_data = json.loads(
            corrections_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read corrections {corrections_path}: {error}") from error
    if not isinstance(corrections_data, dict):
        raise ValueError("corrections.json must contain a JSON object")
    corrections = corrections_data.get("corrections")
    if corrections_data.get("version") != 1 or not isinstance(corrections, list):
        raise ValueError("corrections.json must use version 1 with a corrections array")
    return corrections


def apply_text_corrections(
    segments: list[dict],
    video: Path,
    corrections_path: Path | None,
    corrections: list[dict] | None = None,
) -> None:
    if corrections is None:
        corrections = _read_text_corrections(corrections_path)
    if corrections is None:
        return

    segments_by_id = {segment["id"]: segment for segment in segments}
    for correction in corrections:
        if not isinstance(correction, dict):
            raise ValueError("corrections.json items must be objects")
        source_video = correction.get("video")
        segment_id = correction.get("segment_id")
        find_text = correction.get("find")
        replacement = correction.get("replace")
        if not all(
            isinstance(value, str) and value
            for value in (source_video, segment_id, find_text)
        ) or not isinstance(replacement, str):
            raise ValueError(
                "each correction must contain non-empty video, segment_id, find, "
                "and a string replace"
            )
        if Path(source_video).name != video.name:
            continue
        if segment_id not in segments_by_id:
            raise ValueError(
                f"correction targets missing segment {segment_id} in {video.name}"
            )
        segment = segments_by_id[segment_id]
        occurrences = segment["text"].count(find_text)
        if occurrences != 1:
            raise ValueError(
                f"correction for {video.name} {segment_id} expected exactly one "
                f"occurrence of {find_text!r}, found {occurrences}"
            )
        segment["text"] = segment["text"].replace(find_text, replacement, 1)


def _read_whisper_nbest(
    nbest_path: Path | None,
    video: Path,
) -> dict[tuple[float, float], list[str]]:
    if nbest_path is None:
        return {}
    try:
        data = json.loads(nbest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read Whisper n-best sidecar {nbest_path}: {error}") from error
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Whisper n-best sidecar must be a version 1 JSON object")
    source = data.get("source")
    if not isinstance(source, str) or Path(source).name != video.name:
        raise ValueError(
            f"Whisper n-best sidecar source must match {video.name!r}"
        )
    segments = data.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Whisper n-best sidecar must contain a segments array")

    alternatives_by_timing: dict[tuple[float, float], list[str]] = {}
    for index, segment in enumerate(segments, 1):
        if not isinstance(segment, dict):
            raise ValueError(f"Whisper n-best segment {index} must be an object")
        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Whisper n-best segment {index} must contain numeric start and end"
            ) from error
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError(f"Whisper n-best segment {index} has invalid timing")
        alternatives = segment.get("alternatives")
        if not isinstance(alternatives, list) or any(
            not isinstance(text, str) for text in alternatives
        ):
            raise ValueError(
                f"Whisper n-best segment {index} alternatives must be an array of strings"
            )
        key = (round(start, 3), round(end, 3))
        if key in alternatives_by_timing:
            raise ValueError(
                f"Whisper n-best sidecar contains duplicate timing {key}"
            )
        alternatives_by_timing[key] = [
            text.strip() for text in alternatives if text.strip()
        ]
    return alternatives_by_timing


def _read_language_model(model_path: Path) -> dict:
    try:
        model = json.loads(model_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read language model {model_path}: {error}") from error
    if not isinstance(model, dict):
        raise ValueError(f"language model {model_path} must contain a JSON object")
    try:
        score_text("التحقق", model)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"invalid language model {model_path}: {error}") from error
    return model


def _rank_text_candidates(
    baseline_text: str,
    baseline_source: str,
    whisper_text: str,
    cohere_text: str,
    cohere_valid: bool,
    text_source: str,
    nbest_alternatives: list[str],
    language_model: dict,
) -> tuple[str, str]:
    candidates = [(baseline_text, baseline_source), (whisper_text, "whisper")]
    if text_source == "cohere" and cohere_valid:
        candidates.append((cohere_text, "cohere"))
    candidates.extend((text, "whisper") for text in nbest_alternatives)

    seen: set[tuple[str, ...]] = set()
    best_text = baseline_text
    best_source = baseline_source
    best_score = float("-inf")
    for text, source in candidates:
        normalized = tuple(normalize_words(text))
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        candidate_score = score_text(text, language_model)
        if candidate_score > best_score:
            best_text = text
            best_source = source
            best_score = candidate_score
    return best_text, best_source


def clean_word_timestamps(words, duration: float) -> list[dict]:
    """Keep valid Whisper word timings, clipped to the video duration."""
    cleaned = []
    if not isinstance(words, list):
        return cleaned
    for word in words:
        if not isinstance(word, dict):
            continue
        try:
            word_start = float(word["start"])
            word_end = float(word["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(word_start) or not math.isfinite(word_end):
            continue
        word_start = max(0.0, min(word_start, duration))
        word_end = max(word_start, min(word_end, duration))
        if word_end <= word_start:
            continue
        try:
            probability = round(float(word.get("probability") or 0.0), 3)
        except (TypeError, ValueError):
            probability = 0.0
        if not math.isfinite(probability):
            probability = 0.0
        cleaned.append({
            "start": round(word_start, 3),
            "end": round(word_end, 3),
            "word": str(word.get("word", "")).strip(),
            "probability": probability,
        })
    return cleaned


def merge_transcripts(
    video: Path,
    whisper_path: Path,
    cohere_path: Path,
    output_path: Path,
    text_source: str,
    corrections_path: Path | None = None,
    lm_model_path: Path | None = None,
    whisper_nbest_path: Path | None = None,
) -> dict:
    if whisper_nbest_path is not None and lm_model_path is None:
        raise ValueError("Whisper n-best sidecar requires a language model")
    duration = get_video_duration(video)
    whisper = json.loads(whisper_path.read_text(encoding="utf-8"))
    cohere = (
        json.loads(cohere_path.read_text(encoding="utf-8"))
        if cohere_path.is_file()
        else {"segments": []}
    )
    whisper_source = Path(str(whisper.get("source", video.name))).name
    if whisper_source != video.name:
        raise ValueError(
            f"Whisper transcript source {whisper_source!r} does not match {video.name!r}"
        )
    cohere_source = cohere.get("source")
    if cohere_source and Path(str(cohere_source)).name != video.name:
        raise ValueError(
            f"Cohere transcript source {cohere_source!r} does not match {video.name!r}"
        )
    whisper_segments = whisper["segments"]
    cohere_segments = cohere.get("segments", [])
    language_model = (
        _read_language_model(lm_model_path)
        if lm_model_path is not None
        else None
    )
    nbest_by_timing = (
        _read_whisper_nbest(whisper_nbest_path, video)
        if language_model is not None
        else {}
    )
    corrections = (
        _read_text_corrections(corrections_path)
        if language_model is not None
        else None
    )
    corrected_segment_ids = {
        correction["segment_id"]
        for correction in corrections or []
        if isinstance(correction, dict)
        and isinstance(correction.get("video"), str)
        and Path(correction["video"]).name == video.name
        and isinstance(correction.get("segment_id"), str)
    }
    cohere_by_timing = {
        (
            round(float(segment["start"]), 3),
            round(float(segment["end"]), 3),
        ): str(segment.get("text", "")).strip()
        for segment in cohere_segments
    }
    merged_segments = []

    for index, whisper_segment in enumerate(whisper_segments):
        start = max(0.0, min(float(whisper_segment["start"]), duration))
        end = max(start, min(float(whisper_segment["end"]), duration))
        if end <= start:
            continue
        start = round(start, 2)
        end = round(min(end, duration), 2)
        duration_seconds = round(max(0.0, end - start), 2)

        whisper_text = str(whisper_segment.get("text", "")).strip()
        cohere_text = ""
        if text_source == "cohere":
            cohere_text = cohere_by_timing.get(
                (round(float(whisper_segment["start"]), 3), round(float(whisper_segment["end"]), 3)),
                "",
            )
            if not cohere_text and index < len(cohere_segments):
                cohere_text = str(
                    cohere_segments[index].get("text", "")
                ).strip()
        cohere_valid = is_clean_cohere_text(cohere_text)
        text = cohere_text if cohere_valid else whisper_text
        selected_source = "cohere" if text_source == "cohere" and cohere_valid else "whisper"
        segment_id = f"seg_{len(merged_segments) + 1:03d}"
        if (
            language_model is not None
            and segment_id not in corrected_segment_ids
        ):
            nbest_alternatives = nbest_by_timing.get(
                (
                    round(float(whisper_segment["start"]), 3),
                    round(float(whisper_segment["end"]), 3),
                ),
                [],
            )
            text, selected_source = _rank_text_candidates(
                text,
                selected_source,
                whisper_text,
                cohere_text,
                cohere_valid,
                text_source,
                nbest_alternatives,
                language_model,
            )

        normalized_whisper = normalize_for_comparison(whisper_text)
        normalized_cohere = normalize_for_comparison(cohere_text)
        if not normalized_whisper or not normalized_cohere:
            text_similarity = 0.0
        else:
            text_similarity = round(
                difflib.SequenceMatcher(
                    None,
                    normalized_whisper,
                    normalized_cohere,
                ).ratio(),
                2,
            )

        is_fallback = text_source == "cohere" and not cohere_valid
        already_cut_class = is_filler(text) or is_hallucination(text)
        review_required = (
            text_similarity < 0.40
            and not is_fallback
            and not already_cut_class
        )
        review_reason = "text_sources_disagree" if review_required else None
        if (
            has_possible_transcription_error(text)
            and not is_fallback
            and not already_cut_class
        ):
            review_required = True
            review_reason = "possible_transcription_error"

        merged_segments.append({
            "id": segment_id,
            "start": start,
            "end": end,
            "duration": duration_seconds,
            "text": text,
            "whisper_text": whisper_text,
            "cohere_text": cohere_text,
            "text_source": selected_source,
            "review_required": review_required,
            "review_reason": review_reason,
            "text_similarity": text_similarity,
            "words": clean_word_timestamps(
                whisper_segment.get("words"),
                duration,
            ),
        })

    apply_text_corrections(
        merged_segments,
        video,
        corrections_path,
        corrections,
    )
    result = {
        "source": video.name,
        "timing_source": "whisper",
        "text_source": text_source,
        "segments": merged_segments,
    }
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="1.mp4")
    parser.add_argument("--whisper")
    parser.add_argument("--cohere")
    parser.add_argument("--corrections", default="corrections.json")
    parser.add_argument("--output", default="transcript_final.json")
    parser.add_argument("--text-source", choices=("cohere", "whisper"), default="cohere")
    parser.add_argument("--lm", choices=("on", "off"), default="off")
    parser.add_argument("--lm-model", default="lm_model.json")
    parser.add_argument(
        "--whisper-nbest",
        help=(
            "Optional version 1 JSON sidecar with source and segments containing "
            "start, end, and alternatives"
        ),
    )
    args = parser.parse_args()
    if args.whisper_nbest and args.lm != "on":
        parser.error("--whisper-nbest requires --lm on")

    video = Path(args.video)
    stem = video.stem
    whisper_path = Path(args.whisper or f"transcript_{stem}_whisper.json")
    cohere_path = Path(args.cohere or f"transcript_{stem}_cohere.json")
    output_path = Path(args.output)

    try:
        result = merge_transcripts(
            video,
            whisper_path,
            cohere_path,
            output_path,
            args.text_source,
            Path(args.corrections),
            Path(args.lm_model) if args.lm == "on" else None,
            Path(args.whisper_nbest) if args.whisper_nbest else None,
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(
        f"Created {output_path}: {len(result['segments'])} segments "
        f"(timings=whisper, text={args.text_source})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
