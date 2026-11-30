import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from analyze import normalize_words
from review import validate_enrichment


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _add_sentence(
    sentences: dict[str, dict[str, Any]],
    text: str,
    source: str,
) -> None:
    normalized = " ".join(normalize_words(text))
    if not normalized:
        return
    entry = sentences.setdefault(normalized, {"text": normalized, "sources": []})
    if source not in entry["sources"]:
        entry["sources"].append(source)


def _collect_text_files(
    text_dirs: list[Path],
    sentences: dict[str, dict[str, Any]],
) -> int:
    count = 0
    for text_dir in text_dirs:
        if not text_dir.is_dir():
            raise ValueError(f"text input directory does not exist: {text_dir}")
        for path in sorted(text_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() != ".txt":
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as error:
                raise ValueError(f"cannot read text file {path}: {error}") from error
            for line_number, line in enumerate(lines, 1):
                if line.strip():
                    source = f"file:{path.relative_to(text_dir)}:{line_number}"
                    _add_sentence(sentences, line, source)
                    count += 1
    return count


def build_lm_corpus(
    text_dirs: list[Path],
    corrections_path: Path,
    enrichment_path: Path,
) -> dict[str, Any]:
    sentences: dict[str, dict[str, Any]] = {}
    file_lines = _collect_text_files(text_dirs, sentences)

    corrections_data = _read_json(corrections_path)
    corrections = corrections_data.get("corrections")
    if corrections_data.get("version") != 1 or not isinstance(corrections, list):
        raise ValueError(
            "corrections.json must use version 1 with a corrections array"
        )
    correction_count = 0
    for index, correction in enumerate(corrections, 1):
        if not isinstance(correction, dict):
            raise ValueError(f"corrections.json item {index} must be an object")
        replacement = correction.get("replace")
        if not isinstance(replacement, str):
            raise ValueError(
                f"corrections.json item {index} must contain a string replace value"
            )
        if replacement.strip():
            source = (
                f"correction:{correction.get('video', '<unknown>')}:"
                f"{correction.get('segment_id', '<unknown>')}:{index}"
            )
            _add_sentence(sentences, replacement, source)
            correction_count += 1

    enrichment = _read_json(enrichment_path)
    try:
        enrichment_segments = validate_enrichment(enrichment)
    except ValueError as error:
        raise ValueError(f"invalid enrichment data: {error}") from error
    approved_count = 0
    for segment in enrichment_segments:
        caption = segment["caption"]
        if caption["status"] != "approved":
            continue
        text = caption.get("text")
        if not isinstance(text, str):
            raise ValueError(
                f"approved caption for {segment.get('segment_id', '<unknown>')} "
                "must contain string text"
            )
        if text.strip():
            source = f"approved:{segment.get('segment_id', '<unknown>')}"
            _add_sentence(sentences, text, source)
            approved_count += 1

    return {
        "version": 1,
        "normalizer": "analyze.normalize_words",
        "sentences": list(sentences.values()),
        "summary": {
            "text_file_lines": file_lines,
            "correction_replacements": correction_count,
            "approved_captions": approved_count,
            "unique_sentences": len(sentences),
        },
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(value, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise ValueError(f"cannot write corpus {path}: {error}") from error


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a normalized Egyptian Arabic LM corpus."
    )
    parser.add_argument(
        "--text-dir",
        action="append",
        type=Path,
        default=[],
        help="folder of local UTF-8 .txt files; may be supplied more than once",
    )
    parser.add_argument("--corrections", type=Path, default=Path("corrections.json"))
    parser.add_argument("--enrichment", type=Path, default=Path("enrichment.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/lm_corpus.json"),
    )
    args = parser.parse_args()

    try:
        protected_paths = {
            args.corrections.resolve(),
            args.enrichment.resolve(),
        }
        if args.output.resolve() in protected_paths:
            raise ValueError("corpus output must not overwrite an input JSON file")
        corpus = build_lm_corpus(
            args.text_dir,
            args.corrections,
            args.enrichment,
        )
        _write_json(args.output, corpus)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    print(
        f"Wrote {args.output}: {corpus['summary']['unique_sentences']} "
        "unique normalized sentences"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
