#!/bin/bash

if [ "$#" -gt 1 ]; then
  echo "Usage: ./run_experiment.sh [A|B|C|D]" >&2
  exit 2
fi

variant="${1:-}"
if [ -n "$variant" ] && [[ ! "$variant" =~ ^[ABCD]$ ]]; then
  echo "Usage: ./run_experiment.sh [A|B|C|D]" >&2
  exit 2
fi

if [ -n "$variant" ]; then
  command=(.venv/bin/python -u experiments.py "$variant")
else
  command=(.venv/bin/python -u experiments.py)
fi

setsid nohup bash -c '
  "$@"
  code=$?
  printf "EXIT CODE: %s at %s\n" "$code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
' bash "${command[@]}" >> experiments.log 2>&1 &

pid=$!
echo "$pid" > experiments.pid
echo "$pid"
