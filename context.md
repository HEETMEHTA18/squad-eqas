# Project Context: Squad-EQAS (Extractive Question Answering System)

Welcome to the **Squad-EQAS** project workspace. This project implements a sentence-level extractive question answering system using the Stanford Question Answering Dataset (SQuAD). Over a structured 6-week NLP roadmap, we proceed from raw dataset exploration up to production REST API endpoints and interactive web applications.

---

## 1. Project Directory Structure
The repository is organized as follows:
- [app/](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/app/): Web application servers and frontend interfaces.
  - [app/server.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/app/server.py): FastAPI server exposing `/health` and `/predict` endpoints.
  - [app/demo.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/app/demo.py): Streamlit web application.
- [data/](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/data/): Training/validation datasets and CSV reports.
- [models/](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/models/): Fine-tuned model weights and checkpoint files.
- [notebooks/](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/): Jupyter notebooks for development and evaluation.
- [report/](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/): Comprehensive word reports (.docx) and plaintext summaries (.txt).
- [results/](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/): Performance charts, plots, and confusion matrices.
- [scripts/](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/): Build scripts and validation pipelines.

---

## 2. Weekly Execution Roadmap

### [Week 1: NLP Foundation & Exploratory Data Analysis](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/week1.md)
- **Objective**: Establish the Python virtual environment, download the SQuAD dataset, run deep exploratory data analysis (EDA) on text lengths and word frequencies, and construct a simple TF-IDF sentence retrieval baseline.
- **Notebook**: [eda.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/eda.ipynb)
- **Script**: [generate_week1_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week1_outputs.py)
- **Deliverables**: [report/week1_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week1_report.docx), [report/week1_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week1_final_output.txt)

### [Week 2: Classical Machine Learning & Feature Extraction](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/week2.md)
- **Objective**: Extract TF-IDF n-grams from (Question, Context Sentence) pairs and train two classical ML classifiers (Logistic Regression and Linear Support Vector Machine) to predict if a sentence contains the answer.
- **Notebook**: [classical_models.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/classical_models.ipynb)
- **Script**: [generate_week2_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week2_outputs.py)
- **Deliverables**: [report/week2_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week2_report.docx), [report/week2_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week2_final_output.txt)

### [Week 3: Pretrained Transformer Fine-Tuning](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/week3.md)
- **Objective**: Set up Hugging Face tokenizer pipelines and fine-tune a pretrained `distilbert-base-uncased` transformer on token sequence pairs. Uses Weighted Cross-Entropy Loss to handle class imbalance.
- **Notebook**: [transformer_model.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/transformer_model.ipynb)
- **Script**: [generate_week3_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week3_outputs.py)
- **Deliverables**: [report/week3_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week3_report.docx), [report/week3_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week3_final_output.txt)

### [Week 4: Productionization & Inference API](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/week4.md)
- **Objective**: Encapsulate model inference inside a FastAPI server with `/health` and `/predict` endpoints, write helper validation tests, and standardize dependency requirements.
- **Notebook**: [week4_inference.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/week4_inference.ipynb)
- **Script**: [generate_week4_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week4_outputs.py)
- **Deliverables**: [report/week4_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week4_report.docx), [report/week4_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week4_final_output.txt)

### [Week 5: Mini Application & Streamlit GUI Dashboard](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/week5.md)
- **Objective**: Construct a Streamlit graphical web application that connects to the FastAPI backend, accepts context documents and questions, highlights the extracted answer sentence, and plots confidence scores.
- **Notebook**: [week5_application.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/week5_application.ipynb)
- **Script**: [generate_week5_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week5_outputs.py)
- **Deliverables**: [report/week5_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week5_report.docx), [report/week5_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week5_final_output.txt)

### [Week 6: Final Presentation & Comprehensive Report](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/week6.md)
- **Objective**: Consolidate project learnings, create a final PowerPoint slide deck summarizing architectural designs, document project limitations and future scopes, and clean up the environment.
- **Script**: [generate_week6_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week6_outputs.py)
- **Deliverables**: [report/week6_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week6_report.docx), [report/week6_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week6_final_output.txt), [report/final_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/final_report.docx), [report/presentation.pptx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/presentation.pptx)

---

## 3. Quickstart Guide

### Environment Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Running the FastAPI REST Server
```bash
uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload
```

### Running the Streamlit App GUI
```bash
streamlit run app/demo.py
```
