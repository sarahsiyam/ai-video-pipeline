#!/bin/bash

setsid nohup bash -c '
  .venv/bin/python -u transcribe_cohere.py "$@"
  code=$?
  printf "EXIT CODE: %s at %s\n" "$code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
' bash "$@" >> cohere.log 2>&1 &

pid=$!
echo "$pid" > cohere.pid
echo "$pid"
