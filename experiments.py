import argparse
import faulthandler
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jiwer
from faster_whisper import WhisperModel

from evaluate import normalize


VIDEO = "4.mp4"
MAX_START = 62.5


faulthandler.enable()


def handle_signal(signum, _frame):
    signal_name = signal.Signals(signum).name
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"SIGNAL: {signal_name} at {timestamp}", file=sys.stderr, flush=True)
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, handle_signal)
signal.signal(signal.SIGHUP, handle_signal)
signal.signal(signal.SIGINT, handle_signal)


def collect_segments(model: WhisperModel, **options: object) -> tuple[list[dict], str]:
    segments, info = model.transcribe(
        VIDEO,
        language="ar",
        **options,
    )
    collected = [
        {
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip(),
        }
        for segment in segments
    ]
    return collected, info.language


def counts(reference: str, hypothesis: str) -> tuple[int, int, int]:
    result = jiwer.process_words(reference, hypothesis)
    substitutions = deletions = insertions = 0
    for alignment in result.alignments[0]:
        reference_count = alignment.ref_end_idx - alignment.ref_start_idx
        hypothesis_count = alignment.hyp_end_idx - alignment.hyp_start_idx
        if alignment.type == "substitute":
            substitutions += min(reference_count, hypothesis_count)
            deletions += reference_count - hypothesis_count
            insertions += hypothesis_count - reference_count
        elif alignment.type == "delete":
            deletions += reference_count
        elif alignment.type == "insert":
            insertions += hypothesis_count
    return substitutions, deletions, insertions


def completed_variants() -> set[str]:
    completed = set()
    results_path = Path("results.jsonl")
    if not results_path.exists():
        return completed
    with results_path.open("r", encoding="utf-8") as results_file:
        for line in results_file:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            variant = record.get("variant")
            if variant in {"A", "B", "C", "D"}:
                completed.add(variant)
    return completed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", nargs="?", choices=("A", "B", "C", "D"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify imports and required files without loading the model",
    )
    args = parser.parse_args()
    if args.check:
        import faster_whisper
        if not Path("4.mp4").is_file():
            raise SystemExit("CHECK FAILED: 4.mp4 is missing")
        if not Path("reference.txt").is_file():
            raise SystemExit("CHECK FAILED: reference.txt is missing")
        try:
            with Path("results.jsonl").open("a", encoding="utf-8"):
                pass
        except OSError as exc:
            raise SystemExit(f"CHECK FAILED: results.jsonl is not writable: {exc}")
        normalized_reference = normalize(
            Path("reference.txt").read_text(encoding="utf-8")
        )
        reference_words = len(normalized_reference.split())
        test_score = jiwer.wer("هذا اختبار", "هذا اختبار")
        print(
            "CHECK OK: imports loaded; 4.mp4 and reference.txt exist; "
            f"results.jsonl is writable; normalized reference words={reference_words}; "
            f"jiwer test WER={test_score:.4f}",
            flush=True,
        )
        return
    selected_variant = args.variant
    reference = normalize(Path("reference.txt").read_text(encoding="utf-8"))
    variants = {
        "A": {"beam_size": 5, "condition_on_previous_text": False, "vad_filter": True},
        "B": {"beam_size": 1, "condition_on_previous_text": False, "vad_filter": True},
        "C": {"beam_size": 5, "condition_on_previous_text": False, "vad_filter": False},
        "D": {
            "beam_size": 5,
            "condition_on_previous_text": False,
            "vad_filter": True,
            "temperature": 0.0,
        },
    }

    if selected_variant:
        variants = {selected_variant: variants[selected_variant]}

    completed = completed_variants()
    model = WhisperModel(
        "large-v3",
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1,
    )
    results = {}
    for name, options in variants.items():
        if name in completed:
            print(f"{name}: SKIPPED (already in results.jsonl)", flush=True)
            continue
        started = time.monotonic()
        segments, language = collect_segments(model, **options)
        filtered_text = normalize(
            " ".join(
                segment["text"]
                for segment in segments
                if segment["start"] < MAX_START
            )
        )
        substitutions, deletions, insertions = counts(reference, filtered_text)
        result = {
            "variant": name,
            "WER": jiwer.wer(reference, filtered_text),
            "CER": jiwer.cer(reference, filtered_text),
            "S": substitutions,
            "D": deletions,
            "I": insertions,
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        results[name] = result
        output = {
            "source": VIDEO,
            "model": "large-v3",
            "language": language,
            "segments": segments,
        }
        Path(f"transcript_variant_{name}.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with Path("results.jsonl").open("a", encoding="utf-8") as results_file:
            results_file.write(json.dumps(result) + "\n")
        print(
            f"{name}: WER={result['WER']:.4f} CER={result['CER']:.4f} "
            f"S={result['S']} D={result['D']} I={result['I']} "
            f"elapsed={result['elapsed_seconds']:.2f}s",
            flush=True,
        )

    print("variant | WER    | CER    | S  | D | I")
    for name, result in results.items():
        print(
            f"{name:7} | {result['WER']:.4f} | {result['CER']:.4f} | "
            f"{result['S']:2d} | {result['D']:1d} | {result['I']:1d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
