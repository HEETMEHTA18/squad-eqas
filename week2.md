# Week 2: Classical Machine Learning & Feature Extraction

## 1. Objectives
- Formulate extractive question answering as a binary classification problem: predict whether a context sentence contains the answer to a question (Label 1) or not (Label 0).
- Extract lexical features using TF-IDF n-grams of both questions and sentences.
- Train and evaluate two classical machine learning classifiers: **Logistic Regression** and **Linear Support Vector Classifier (SVC)**.
- Generate metrics (Accuracy, Precision, Recall, F1, ROC-AUC) and plot confusion matrices.
- Export error examples (False Positives and False Negatives) to investigate model weaknesses.

---

## 2. Key Code Files & Notebooks
- **Notebook**: [notebooks/classical_models.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/classical_models.ipynb)
- **Script**: [scripts/generate_week2_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week2_outputs.py)
- **Shell Runner**: [scripts/run_week2_pipeline.sh](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/run_week2_pipeline.sh)

---

## 3. Visualizations & Outputs
- **Logistic Regression Confusion Matrix**: [results/confusion_matrix_lr.png](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/confusion_matrix_lr.png)
- **Linear SVC Confusion Matrix**: [results/confusion_matrix_svc.png](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/confusion_matrix_svc.png)
- **Error Examples JSON File**: [results/error_examples.json](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/error_examples.json)
- **Model Performance CSV File**: [results/classical_ml_comparison.csv](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/classical_ml_comparison.csv)

---

## 4. Deliverables
- **Formal DOCX Report**: [report/week2_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week2_report.docx)
- **Text Summary**: [report/week2_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week2_final_output.txt)

---

## 5. Main Findings
- Both classical models struggle with the severe **class imbalance** (only ~18% of sentences contain answers).
- **Logistic Regression** and **Linear SVC** achieve around **78-79% overall accuracy**.
- Models suffer from a high number of **False Positives**: sentences containing high word overlap with the question but not actually containing the specific answer are incorrectly classified as containing the answer.
- Classic TF-IDF vectors fail to capture semantic synonyms, resulting in **False Negatives** when questions and answers use different wording.
