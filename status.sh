#!/bin/bash

if [ -f experiments.pid ]; then
  pid=$(cat experiments.pid)
  if kill -0 "$pid" 2>/dev/null; then
    echo "PID $pid: alive"
  else
    echo "PID $pid: not alive"
  fi
else
  echo "PID: no experiments.pid"
fi

uptime -s
date -u
free -h

echo "experiments.log (last 8 lines):"
if [ -f experiments.log ]; then
  tail -n 8 experiments.log
else
  echo "(missing)"
fi

echo "results.jsonl:"
if [ -f results.jsonl ]; then
  cat results.jsonl
else
  echo "(missing)"
fi
