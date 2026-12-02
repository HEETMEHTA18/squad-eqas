# Week 3: Pretrained Transformer Fine-Tuning

## 1. Objectives
- Leverage deep contextual word representations by replacing TF-IDF with a pretrained Transformer.
- Tokenize and format concatenated (Question, Context Sentence) pairs for sequence classification.
- Fine-tune a `distilbert-base-uncased` model for 3 epochs using PyTorch.
- Address class imbalance by implementing a **Weighted Cross-Entropy Loss** function.
- Compare Transformer performance directly against the classical models from Week 2.

---

## 2. Key Code Files & Notebooks
- **Notebook**: [notebooks/transformer_model.ipynb](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/notebooks/transformer_model.ipynb)
- **Script**: [scripts/generate_week3_outputs.py](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/generate_week3_outputs.py)
- **Shell Runner**: [scripts/run_week3_pipeline.sh](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/scripts/run_week3_pipeline.sh)

---

## 3. Visualizations & Outputs
- **Transformer Confusion Matrix**: [results/confusion_matrix_transformer.png](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/confusion_matrix_transformer.png)
- **Training & Validation Loss Curve**: [results/training_loss_curve.png](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/training_loss_curve.png)
- **Transformer Error Examples JSON**: [results/transformer_error_examples.json](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/transformer_error_examples.json)
- **Aggregated Performance CSV File**: [results/model_comparison_updated.csv](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/results/model_comparison_updated.csv)

---

## 4. Deliverables
- **Formal DOCX Report**: [report/week3_report.docx](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week3_report.docx)
- **Text Summary**: [report/week3_final_output.txt](file:///media/heet18/Futuristic1/Heet/ML-RAG/Squad-EQAS/report/week3_final_output.txt)

---

## 5. Main Findings
- Fine-tuning the Transformer significantly improves semantic matching.
- The use of Weighted Cross-Entropy Loss successfully forces the model to balance recall and precision, yielding a superior **F1-score** and **ROC-AUC** compared to classical models.
- Deep contextual embeddings resolve many synonym-related False Negatives, demonstrating DistilBERT's ability to understand context-dependent semantics.
- Training loss decreased consistently across the 3 epochs, showing stable convergence.
