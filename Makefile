# Squad-EQAS — convenience targets
PY := .venv/bin/python

.PHONY: setup weeks api ui services stop eval export train-qa verify test

setup:            ## Create env, install deps, export reference model
	bash setup.sh

weeks:            ## Run Week 1 -> Week 6 end-to-end (logs/ weekN.log)
	bash scripts/run_all_weeks.sh

api:              ## Start FastAPI only
	$(PY) -m uvicorn app.server:app --host 127.0.0.1 --port 8000

ui:               ## Start Streamlit only
	$(PY) -m streamlit run streamlit_app.py

services:         ## Start API + Streamlit (background, with health checks)
	bash scripts/start_services.sh

stop:             ## Stop API + Streamlit
	bash scripts/stop_services.sh

eval:             ## Evaluate project checkpoint + HF reference on SQuAD
	$(PY) tests/evaluate_qa.py --n-samples 200 --reference

export:           ## Re-export the reference QA model into models/
	$(PY) scripts/export_reference_model.py

train-qa:         ## Fine-tune a corrected QA span model (small default run)
	$(PY) scripts/train_qa_fixed.py --train-size 2000 --val-size 500 --epochs 2

verify:           ## Check that every weekly deliverable exists and looks sane
	$(PY) scripts/verify_project.py
