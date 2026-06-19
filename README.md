# Squad-EQAS Week 1

Week 1 deliverable for an extractive question answering system using the SQuAD dataset.

## Goal

Understand SQuAD, inspect the dataset deeply, study BERT tokenization, learn answer span mapping, and prepare a clean baseline pipeline before transformer fine-tuning.

## Folder Structure

```text
Squad-EQAS/
├── app/
├── data/
├── models/
├── notebooks/
│   └── eda.ipynb
├── report/
│   ├── week1_report.docx
│   └── week1_final_output.txt
├── results/
│   ├── answer_length_plot.png
│   ├── context_length_plot.png
│   ├── question_length_plot.png
│   └── top_frequent_words.png
├── requirements.txt
└── scripts/
    └── generate_week1_outputs.py
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Generate Outputs

```bash
python scripts/generate_week1_outputs.py
```

The script loads SQuAD, computes EDA statistics, creates visualizations, builds a simple TF-IDF sentence retrieval baseline, writes a DOCX report, and creates the final TXT summary.

## Week 1 Outputs

- `notebooks/eda.ipynb`
- `data/dataset_analysis.csv`
- `results/question_length_plot.png`
- `results/context_length_plot.png`
- `results/answer_length_plot.png`
- `results/top_frequent_words.png`
- `report/week1_report.docx`
- `report/week1_final_output.txt`

