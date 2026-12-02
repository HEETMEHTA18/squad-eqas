#!/usr/bin/env bash
# Start every Squad-EQAS service:
#   1) FastAPI inference API  -> http://127.0.0.1:8000  (docs at /docs)
#   2) Streamlit dashboard    -> http://localhost:8501
#
# Logs and PIDs are written under logs/. Safe to re-run (skips running services).
set -u

cd "$(dirname "$0")/.." || exit 1
mkdir -p logs

PY=".venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

API_HOST="127.0.0.1"
API_PORT="8000"
UI_PORT="8501"

is_up() { curl -sf --max-time 2 "$1" >/dev/null 2>&1; }

echo "Using interpreter: $PY"

# --- 1. FastAPI backend ---------------------------------------------------
if is_up "http://${API_HOST}:${API_PORT}/health"; then
  echo "[api] already running at http://${API_HOST}:${API_PORT}"
else
  echo "[api] starting uvicorn ..."
  nohup "$PY" -m uvicorn app.server:app --host "$API_HOST" --port "$API_PORT" \
    > logs/api.log 2>&1 &
  echo $! > logs/api.pid
fi

# --- 2. Streamlit frontend -----------------------------------------------
if is_up "http://127.0.0.1:${UI_PORT}/_stcore/health"; then
  echo "[ui] already running at http://localhost:${UI_PORT}"
else
  echo "[ui] starting streamlit ..."
  nohup "$PY" -m streamlit run streamlit_app.py \
    --server.address 0.0.0.0 --server.port "$UI_PORT" --server.headless true \
    > logs/streamlit.log 2>&1 &
  echo $! > logs/streamlit.pid
fi

# --- Wait for health ------------------------------------------------------
for i in $(seq 1 40); do
  api_ok="no"; ui_ok="no"
  is_up "http://${API_HOST}:${API_PORT}/health" && api_ok="yes"
  is_up "http://127.0.0.1:${UI_PORT}/_stcore/health" && ui_ok="yes"
  if [ "$api_ok" = "yes" ] && [ "$ui_ok" = "yes" ]; then
    break
  fi
  sleep 1
done

echo
echo "================ SERVICE STATUS ================"
if is_up "http://${API_HOST}:${API_PORT}/health"; then
  echo "API        : UP    http://${API_HOST}:${API_PORT}  (docs: /docs)"
  curl -s "http://${API_HOST}:${API_PORT}/health"; echo
else
  echo "API        : DOWN  (see logs/api.log)"
fi
if is_up "http://127.0.0.1:${UI_PORT}/_stcore/health"; then
  echo "Streamlit  : UP    http://localhost:${UI_PORT}"
else
  echo "Streamlit  : DOWN  (see logs/streamlit.log)"
fi
echo "================================================"
