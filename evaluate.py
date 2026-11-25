import json
import re
from pathlib import Path

import jiwer


DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670]")


def normalize(text: str) -> str:
    text = DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")
    text = re.sub(r"[أإآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def load_texts() -> tuple[str, str]:
    reference = Path("reference.txt").read_text(encoding="utf-8")
    transcript = json.loads(
        Path("transcript.json").read_text(encoding="utf-8")
    )
    hypothesis = " ".join(
        segment["text"]
        for segment in transcript["segments"]
        if segment["start"] < 62.5
    )
    return normalize(reference), normalize(hypothesis)


def print_word_diff(reference: str, hypothesis: str) -> None:
    result = jiwer.process_words(reference, hypothesis)
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    counts = {"substitute": 0, "delete": 0, "insert": 0}

    print("Word-level diff (all mismatches):")
    mismatch_number = 0
    for alignment in result.alignments[0]:
        if alignment.type == "equal":
            continue
        mismatch_number += 1
        reference_count = alignment.ref_end_idx - alignment.ref_start_idx
        hypothesis_count = alignment.hyp_end_idx - alignment.hyp_start_idx
        if alignment.type == "substitute":
            counts["substitute"] += min(reference_count, hypothesis_count)
            counts["delete"] += reference_count - hypothesis_count
            counts["insert"] += hypothesis_count - reference_count
        elif alignment.type == "delete":
            counts["delete"] += reference_count
        else:
            counts["insert"] += hypothesis_count
        expected = reference_words[alignment.ref_start_idx : alignment.ref_end_idx]
        actual = hypothesis_words[alignment.hyp_start_idx : alignment.hyp_end_idx]
        print(f"{mismatch_number}. {alignment.type}: reference={expected!r} hypothesis={actual!r}")

    if not mismatch_number:
        print("(none)")
    print(
        "Counts: "
        f"S={counts['substitute']} D={counts['delete']} I={counts['insert']}"
    )


def print_side_by_side(reference: str, hypothesis: str) -> None:
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    print("Normalized reference | normalized hypothesis:")
    for index in range(max(len(reference_words), len(hypothesis_words))):
        expected = reference_words[index] if index < len(reference_words) else ""
        actual = hypothesis_words[index] if index < len(hypothesis_words) else ""
        print(f"{index + 1:03d}: {expected:<20} | {actual}")


def main() -> None:
    reference, hypothesis = load_texts()
    print(f"WER: {jiwer.wer(reference, hypothesis):.4f}")
    print(f"CER: {jiwer.cer(reference, hypothesis):.4f}")
    print_side_by_side(reference, hypothesis)
    print_word_diff(reference, hypothesis)


if __name__ == "__main__":
    main()
