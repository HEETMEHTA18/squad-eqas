#!/usr/bin/env bash
# One-shot environment setup for Squad-EQAS.
#
# Creates a virtual environment that reuses the machine's existing
# torch/transformers installs (via --system-site-packages), then installs the
# remaining dependencies, the NLTK stopword corpus, and exports the reference
# QA model so the API works offline.
set -e

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "Creating .venv (reusing system site-packages) ..."
  python3 -m venv --system-site-packages .venv
fi

PY=".venv/bin/python"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q streamlit nltk fastapi uvicorn python-docx python-pptx \
  pandas numpy scikit-learn matplotlib seaborn

echo "Downloading NLTK stopwords ..."
"$PY" -m nltk.downloader -q stopwords || true

if [ ! -d "models/qa_reference_distilbert_squad/model" ]; then
  echo "Exporting reference QA model for offline serving ..."
  "$PY" scripts/export_reference_model.py
fi

echo
echo "Setup complete."
echo "  Run all weeks:   bash scripts/run_all_weeks.sh"
echo "  Start services:  bash scripts/start_services.sh"
echo "  Evaluate:        $PY tests/evaluate_qa.py --n-samples 200 --reference"
