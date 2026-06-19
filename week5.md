# Week 5: Mini Application & Streamlit GUI Dashboard

## 1. Objectives
- Develop an interactive graphical front-end application to present the extractive QA system to non-technical users.
- Connect the frontend GUI dashboard to the Uvicorn REST API server backend via HTTP POST requests.
- Implement robust, localized fallback model loading using PyTorch inside the Streamlit process, allowing continuous app usability even if the FastAPI backend server is offline.
- Integrate interactive visualization charts to inspect confidence distributions over sentences.

---

## 2. Key Code Files & Notebooks
- **Notebook**: [notebooks/week5_application.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/week5_application.ipynb)
- **Frontend Dashboard Application**: [app/demo.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/app/demo.py)
- **Script**: [scripts/generate_week5_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week5_outputs.py)

---

## 3. Visualizations & Outputs
- **Streamlit Interactive GUI**: Launch the interface locally using `streamlit run app/demo.py`. The interface dynamically highlights the extracted answer sentence and displays a confidence score bar chart.

---

## 4. Deliverables
- **Formal DOCX Report**: [report/week5_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week5_report.docx)
- **Text Summary**: [report/week5_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week5_final_output.txt)

---

## 5. Main Findings
- A client-server design separating the backend REST API from the frontend Streamlit dashboard ensures modularity and clean scaling.
- Programmatic local fallback logic inside the UI client successfully bypasses server offline issues by executing raw model prediction locally using imported PyTorch server configurations.
- Real-time sentence-level score graphs provide clear explainability by visualizing model confidence levels across the entire context paragraph.
