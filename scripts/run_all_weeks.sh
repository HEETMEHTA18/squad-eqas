#!/usr/bin/env bash
# Run every weekly deliverable end-to-end: Week 1 -> Week 6.
# Each week writes its own log to logs/weekN.log; a summary goes to logs/run_all.log.
#
# Usage:  bash scripts/run_all_weeks.sh
set -u

cd "$(dirname "$0")/.." || exit 1
mkdir -p logs

PY=".venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

# Keep a safety copy of the existing analysis data in case Week 1 needs a rerun.
if [ -f data/dataset_analysis.csv ] && [ ! -f data/dataset_analysis.backup.csv ]; then
  cp data/dataset_analysis.csv data/dataset_analysis.backup.csv
  echo "Backed up data/dataset_analysis.csv -> data/dataset_analysis.backup.csv"
fi

: > logs/run_all.log
echo "Interpreter: $PY" | tee -a logs/run_all.log

for w in 1 2 3 4 5 6; do
  script="scripts/generate_week${w}_outputs.py"
  log="logs/week${w}.log"
  echo "=== Week ${w}: ${script} ===" | tee -a logs/run_all.log
  # Retry once: transient HF/network timeouts shouldn't abort the whole pipeline.
  start=$(date +%s)
  if "$PY" "$script" > "$log" 2>&1; then
    status="OK"
  elif "$PY" "$script" > "$log" 2>&1; then
    status="OK (after retry)"
  else
    status="FAILED"
  fi
  dur=$(( $(date +%s) - start ))
  echo "Week ${w}: ${status} (${dur}s) -> ${log}" | tee -a logs/run_all.log
done

echo "ALL_WEEKS_DONE $(date -Iseconds)" | tee -a logs/run_all.log
