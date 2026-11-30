import argparse
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from analyze import normalize_words


MODEL_VERSION = 1
UNKNOWN_TOKEN = "<unk>"
BEGIN_TOKEN = "<s>"
END_TOKEN = "</s>"
DEFAULT_ALPHA = 0.1
DEFAULT_WEIGHTS = (0.1, 0.3, 0.6)


def build_model(
    corpus: dict[str, Any],
    alpha: float = DEFAULT_ALPHA,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> dict[str, Any]:
    if corpus.get("version") != 1 or not isinstance(corpus.get("sentences"), list):
        raise ValueError("corpus must use version 1 with a sentences array")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("smoothing alpha must be a positive finite number")
    if len(weights) != 3 or any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("weights must contain three finite non-negative values")
    weight_total = sum(weights)
    if weight_total <= 0:
        raise ValueError("at least one n-gram weight must be positive")
    normalized_weights = [weight / weight_total for weight in weights]

    unigram_counts: Counter[str] = Counter()
    bigram_counts: dict[str, Counter[str]] = defaultdict(Counter)
    trigram_counts: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    vocabulary = {UNKNOWN_TOKEN, END_TOKEN}
    seen_sentences = set()

    for index, record in enumerate(corpus["sentences"], 1):
        if not isinstance(record, dict) or not isinstance(record.get("text"), str):
            raise ValueError(f"corpus sentence {index} must contain string text")
        words = normalize_words(record["text"])
        if not words:
            continue
        sentence = tuple(words)
        if sentence in seen_sentences:
            continue
        seen_sentences.add(sentence)
        vocabulary.update(words)

        previous_two = BEGIN_TOKEN
        previous_one = BEGIN_TOKEN
        for token in (*words, END_TOKEN):
            unigram_counts[token] += 1
            bigram_counts[previous_one][token] += 1
            trigram_counts[previous_two][previous_one][token] += 1
            previous_two, previous_one = previous_one, token

    if not seen_sentences:
        raise ValueError("corpus contains no non-empty sentences")

    return {
        "version": MODEL_VERSION,
        "algorithm": "interpolated_add_k_trigram",
        "normalizer": "analyze.normalize_words",
        "alpha": alpha,
        "weights": normalized_weights,
        "vocabulary": sorted(vocabulary),
        "unigram_counts": dict(sorted(unigram_counts.items())),
        "bigram_counts": {
            context: dict(sorted(counts.items()))
            for context, counts in sorted(bigram_counts.items())
        },
        "trigram_counts": {
            first: {
                second: dict(sorted(counts.items()))
                for second, counts in sorted(contexts.items())
            }
            for first, contexts in sorted(trigram_counts.items())
        },
        "sentence_count": len(seen_sentences),
    }


def _conditional_probability(
    counts: dict[str, Any],
    context: tuple[str, ...],
    token: str,
    alpha: float,
    vocabulary_size: int,
) -> float:
    if len(context) == 0:
        unigram_counts = counts["unigram_counts"]
        total = sum(unigram_counts.values())
        return (
            unigram_counts.get(token, 0) + alpha
        ) / (total + alpha * vocabulary_size)

    if len(context) == 1:
        context_counts = counts["bigram_counts"].get(context[0], {})
    elif len(context) == 2:
        context_counts = (
            counts["trigram_counts"]
            .get(context[0], {})
            .get(context[1], {})
        )
    else:
        raise ValueError("only unigram, bigram, and trigram contexts are supported")

    total = sum(context_counts.values())
    return (context_counts.get(token, 0) + alpha) / (
        total + alpha * vocabulary_size
    )


def score_text(text: str, model: dict[str, Any]) -> float:
    if model.get("version") != MODEL_VERSION:
        raise ValueError(f"unsupported language-model version: {model.get('version')}")
    if model.get("algorithm") != "interpolated_add_k_trigram":
        raise ValueError(f"unsupported language-model algorithm: {model.get('algorithm')}")
    words = normalize_words(text)
    if not words:
        raise ValueError("candidate text must contain at least one normalized word")

    vocabulary = set(model.get("vocabulary", []))
    if not vocabulary or UNKNOWN_TOKEN not in vocabulary:
        raise ValueError("language model has an invalid vocabulary")
    vocabulary_size = len(vocabulary)
    alpha = float(model["alpha"])
    unigram_weight, bigram_weight, trigram_weight = model["weights"]
    tokens = [
        word if word in vocabulary else UNKNOWN_TOKEN
        for word in (*words, END_TOKEN)
    ]

    total_log_probability = 0.0
    previous_two = BEGIN_TOKEN
    previous_one = BEGIN_TOKEN
    for token in tokens:
        probability = (
            unigram_weight
            * _conditional_probability(model, (), token, alpha, vocabulary_size)
            + bigram_weight
            * _conditional_probability(
                model,
                (previous_one,),
                token,
                alpha,
                vocabulary_size,
            )
            + trigram_weight
            * _conditional_probability(
                model,
                (previous_two, previous_one),
                token,
                alpha,
                vocabulary_size,
            )
        )
        total_log_probability += math.log10(probability)
        previous_two, previous_one = previous_one, token
    return total_log_probability / len(tokens)


def _read_corpus(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read corpus {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"corpus {path} must contain a JSON object")
    return value


def _write_model(path: Path, model: dict[str, Any]) -> None:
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
            json.dump(model, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise ValueError(f"cannot write language model {path}: {error}") from error


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a small smoothed trigram model from lm_corpus.json."
    )
    parser.add_argument("--input", type=Path, default=Path("/tmp/lm_corpus.json"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/lm_model.json"))
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    args = parser.parse_args()

    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("model output must not overwrite its corpus input")
        model = build_model(_read_corpus(args.input), alpha=args.alpha)
        _write_model(args.output, model)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))

    print(
        f"Wrote {args.output}: {model['sentence_count']} sentences, "
        f"{len(model['vocabulary'])} vocabulary items"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
