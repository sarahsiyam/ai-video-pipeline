import argparse
import json
from pathlib import Path

from analyze import analyze as analyze_rules
from analyze import normalize_words


OUTRO_PHRASES = (
    "اشتركوا في القناة",
    "لا تنسوا الاشتراك",
    "شكرا للمشاهدة",
    "شكرا على المشاهدة",
    "شكرا لمشاهدتكم",
    "الى اللقاء",
)
LOW_VALUE_PHRASES = {
    ("ايوه",),
    ("تمام",),
    ("اوكي",),
    ("ماشي",),
    ("حلو",),
    ("اه",),
    ("امم",),
    ("مم",),
    ("ممم",),
}
def _phrase_tokens(phrase: str) -> tuple[str, ...]:
    return tuple(normalize_words(phrase))


def _contains_phrase(words: list[str], phrases: tuple[str, ...]) -> bool:
    for phrase in phrases:
        phrase_words = _phrase_tokens(phrase)
        length = len(phrase_words)
        if length and any(
            words[index:index + length] == list(phrase_words)
            for index in range(len(words) - length + 1)
        ):
            return True
    return False


def _has_repetition(words: list[str]) -> bool:
    if any(
        words[index] == words[index + 1] == words[index + 2]
        for index in range(len(words) - 2)
    ):
        return True

    for phrase_length in range(2, min(6, len(words) // 2 + 1)):
        for start in range(len(words) - phrase_length * 2 + 1):
            phrase = words[start:start + phrase_length]
            following = words[start + phrase_length:start + phrase_length * 2]
            if phrase == following:
                return True
    return False


def _off_topic(
    words: list[str],
    source: dict,
    segment: dict,
) -> bool:
    topic = segment.get("topic", source.get("topic"))
    keywords = segment.get("topic_keywords", source.get("topic_keywords"))
    if not topic and not keywords:
        return False

    anchors = set(normalize_words(str(topic or "")))
    if isinstance(keywords, list):
        anchors.update(
            word
            for keyword in keywords
            for word in normalize_words(str(keyword))
        )
    elif keywords:
        anchors.update(normalize_words(str(keywords)))
    return bool(anchors) and not anchors.intersection(words)


def _semantic_result(
    segment: dict,
    base_result: dict,
    source: dict,
) -> tuple[str, str, float]:
    text = str(segment.get("text", "")).strip()
    words = normalize_words(text)
    base_action = str(base_result["action"])
    base_reason = str(base_result["reason"])
    base_confidence = float(base_result["confidence"])

    if base_action == "cut" and base_reason == "filler":
        return "cut", "filler", base_confidence
    if _contains_phrase(words, OUTRO_PHRASES):
        return "cut", "outro", 0.95
    if base_action == "cut":
        return "cut", base_reason, base_confidence

    if segment.get("review_required") is True:
        return "review", "uncertain_transcription", 0.50
    similarity = segment.get("text_similarity")
    used_whisper_fallback = segment.get("text_source") == "whisper"
    if (
        not used_whisper_fallback
        and isinstance(similarity, (int, float))
        and similarity < 0.40
    ):
        return "review", "uncertain_transcription", 0.50

    if _has_repetition(words):
        return "review", "repetition", 0.65
    if _off_topic(words, source, segment):
        return "review", "off_topic", 0.60

    duration = max(
        0.0,
        float(segment.get("end", 0.0)) - float(segment.get("start", 0.0)),
    )
    if duration <= 2.0 and tuple(words) in LOW_VALUE_PHRASES:
        return "cut", "low_value_segment", 0.75

    if base_action == "review":
        return "review", "uncertain_transcription", base_confidence
    return "keep", base_reason, base_confidence


def analyze(data: dict) -> dict:
    rule_result = analyze_rules(data)
    source_segments = {
        str(segment.get("id", "")): segment
        for segment in data.get("segments", [])
    }

    output_segments = []
    for rule_segment in rule_result["segments"]:
        segment_id = str(rule_segment.get("id", ""))
        source_segment = source_segments.get(segment_id)
        if source_segment is None:
            action = rule_segment["action"]
            reason = rule_segment["reason"]
            confidence = float(rule_segment["confidence"])
        else:
            action, reason, confidence = _semantic_result(
                source_segment,
                rule_segment,
                data,
            )
        output_segments.append({
            "id": segment_id,
            "action": action,
            "reason": reason,
            "confidence": round(min(1.0, max(0.0, confidence)), 2),
        })

    return {
        "version": 1,
        "source": rule_result["source"],
        "summary": {
            "total_segments": len(output_segments),
            "keep": sum(item["action"] == "keep" for item in output_segments),
            "cut": sum(item["action"] == "cut" for item in output_segments),
            "review": sum(item["action"] == "review" for item in output_segments),
        },
        "segments": output_segments,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="transcript_final.json")
    parser.add_argument("--output", default="cut_list_llm.json")
    args = parser.parse_args()

    input_path = Path(args.input)
    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"cannot read {input_path}: {error}")
    if not isinstance(data.get("segments"), list):
        parser.error(f"{input_path} must contain a segments array")

    result = analyze(data)
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Created {args.output}: "
        f"keep={result['summary']['keep']} "
        f"cut={result['summary']['cut']} "
        f"review={result['summary']['review']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
