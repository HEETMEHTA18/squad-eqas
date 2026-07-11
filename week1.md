# Week 1: NLP Foundation & Exploratory Data Analysis

## 1. Objectives
- Establish a clean development workspace and install all dependencies.
- Perform deep Exploratory Data Analysis (EDA) on the Stanford Question Answering Dataset (SQuAD).
- Analyze data properties, including word distributions, context lengths, question lengths, and answer lengths.
- Implement a baseline Sentence Retrieval pipeline using TF-IDF and Cosine Similarity.
- Export key visualizations and a formal word report.

---

## 2. Key Code Files & Notebooks
- **Notebook**: [notebooks/eda.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/eda.ipynb)
- **Script**: [scripts/generate_week1_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week1_outputs.py)

---

## 3. Visualizations & Outputs
- **Question Length Distribution**: [results/question_length_plot.png](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/question_length_plot.png)
- **Context Length Distribution**: [results/context_length_plot.png](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/context_length_plot.png)
- **Answer Length Distribution**: [results/answer_length_plot.png](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/answer_length_plot.png)
- **Word Cloud Frequency**: [results/top_frequent_words.png](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/top_frequent_words.png)
- **Extracted EDA CSV File**: [data/dataset_analysis.csv](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/data/dataset_analysis.csv)

---

## 4. Deliverables
- **Formal DOCX Report**: [report/week1_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week1_report.docx)
- **Text Summary**: [report/week1_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week1_final_output.txt)

---

## 5. Main Findings
- SQuAD questions average **10-15 words** in length.
- Context paragraphs average **110-150 words** in length.
- The majority of answers are very short, consisting of **1-3 words**.
- The TF-IDF cosine-similarity sentence retriever serves as a simple baseline, achieving **~51% accuracy** in selecting the exact context sentence containing the answer string.
