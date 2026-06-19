# Week 4: Productionization & Inference API

## 1. Objectives
- Transition the extractive QA pipeline from Jupyter Notebooks into production-grade Python scripts and APIs.
- Develop a lightweight REST API server using **FastAPI** to expose `/health` and `/predict` endpoints.
- Establish clean, automated model fallback handling to ensure the application starts even if custom weights are missing.
- Write robust, directory-agnostic test helpers in the notebook to start/stop the server, perform validations, and monitor output streams.
- Refactor the code for standard environment configuration.

---

## 2. Key Code Files & Notebooks
- **Notebook**: [notebooks/week4_inference.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/week4_inference.ipynb)
- **FastAPI Server Implementation**: [app/server.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/app/server.py)
- **Offline Inference Helper Script**: [scripts/generate_week4_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week4_outputs.py)
- **Production Requirements**: [requirements.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/requirements.txt)

---

## 3. Visualizations & Outputs
- **Model Smoke Test Output**: [results/week4_smoke_test.json](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/week4_smoke_test.json)

---

## 4. Deliverables
- **Formal DOCX Report**: [report/week4_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week4_report.docx)
- **Text Summary**: [report/week4_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week4_final_output.txt)

---

## 5. Main Findings
- FastAPI and Uvicorn provide a fast, asynchronous foundation for serving transformer-based inference.
- An automated fallback mechanism successfully loads `distilbert-base-uncased` from Hugging Face if local fine-tuned checkpoints are corrupted, preventing server start-up crashes.
- Incorporating dynamic startup polling (instead of static sleep times) in tests guarantees reliable verification of the API endpoints during integration checks.
- API validation shows correct responses, returning predicted context sentences, confidence levels, and candidate sentence scores.
