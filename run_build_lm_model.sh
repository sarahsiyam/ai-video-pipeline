#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CORPUS="${1:-/tmp/lm_corpus.json}"
MODEL="${2:-/tmp/lm_model.json}"

exec "$ROOT/.venv/bin/python" "$ROOT/language_model.py" \
  --input "$CORPUS" \
  --output "$MODEL"
