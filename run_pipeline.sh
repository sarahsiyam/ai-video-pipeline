#!/bin/bash

setsid nohup bash -c '
  .venv/bin/python -u pipeline.py "$@"
  code=$?
  printf "EXIT CODE: %s at %s\n" "$code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
' bash "$@" >> pipeline.log 2>&1 &

pid=$!
echo "$pid" > pipeline.pid
echo "$pid"
