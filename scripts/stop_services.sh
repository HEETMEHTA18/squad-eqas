#!/usr/bin/env bash
# Stop the FastAPI and Streamlit services started by start_services.sh.
set -u

cd "$(dirname "$0")/.." || exit 1

for name in api streamlit; do
  pidfile="logs/${name}.pid"
  if [ -f "$pidfile" ]; then
    pid="$(cat "$pidfile")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null && echo "Stopped ${name} (pid ${pid})"
    else
      echo "${name} not running (stale pid ${pid})"
    fi
    rm -f "$pidfile"
  else
    echo "${name}: no pid file"
  fi
done
