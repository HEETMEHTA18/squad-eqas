# Squad-EQAS — Extractive Question Answering System

An end-to-end extractive QA system built on the **Stanford Question Answering
Dataset (SQuAD)**. Given a question and a context passage, it returns the answer
as a span copied from the context, and serves it through a FastAPI backend and a
Streamlit dashboard.

> **Status:** Weeks 1–6 run end-to-end. The API answers with a known-good
> SQuAD-tuned DistilBERT model (`models/qa_reference_distilbert_squad`) while the
> project's own QA-span trainer is validated with a corrected label mapping.

---

## 1. What it does

| Layer | Technology |
|---|---|
| EDA | pandas, matplotlib, seaborn, NLTK |
| Classical baseline | TF-IDF + MiniLM embeddings → Logistic Regression / Linear SVC |
| Transformer | `distilbert-base-uncased` sequence classifier (weighted CE) |
| Span QA | `distilbert` QA head (start/end logits) |
| Backend | FastAPI + Uvicorn (`/health`, `/predict`) |
| Frontend | Streamlit (QA, compare, SQuAD browser, monitor, settings) |
| Experiments | `experiments/` (model zoo, sweep, k-fold, generative, RAG, ablation, benchmark, ensemble, eval) |

## 2. Quick start

```bash
bash setup.sh                 # create .venv, install deps, export QA model
bash scripts/run_all_weeks.sh # run Week 1 -> Week 6 (logs/hour)
bash scripts/start_services.sh# start API (:8000) + Streamlit (:8501)
```

Then open:

- **Dashboard:** http://localhost:8501
- **API docs:** http://127.0.0.1:8000/docs

Stop everything with `bash scripts/stop_services.sh`.

### Make targets

```bash
make setup      # environment
make weeks      # all weekly pipelines
make services   # API + UI
make stop
make eval       # SQuAD evaluation report
```

## 3. Project layout

```text
Squad-EQAS/
├── app/                 server.py (FastAPI), demo.py (Streamlit)
├── data/                dataset_analysis.csv, dataset_statistics.json
├── models/              trained / exported checkpoints
├── experiments/         comprehensive experiment framework
├── notebooks/           weekly notebooks
├── report/              weekly + final DOCX/PPTX reports
├── results/             metrics CSV/JSON and plots
├── scripts/             week generators, runners, exporters
├── tests/               evaluate_qa.py (reproducible evaluation)
├── streamlit_app.py     Streamlit Cloud entry point
└── setup.sh, Makefile, requirements.txt (cloud) + requirements-full.txt
```

## 4. Weekly roadmap

| Week | Deliverable | Entry point |
|---|---|---|
| 1 | SQuAD EDA, tokenization study, TF-IDF baseline | `scripts/generate_week1_outputs.py` |
| 2 | Classical sentence selection (LR / LinearSVC) | `scripts/generate_week2_outputs.py` |
| 3 | DistilBERT sequence-classifier fine-tune | `scripts/generate_week3_outputs.py` |
| 4 | FastAPI inference API + smoke test | `scripts/generate_week4_outputs.py` |
| 5 | Streamlit dashboard | `app/demo.py` |
| 6 | Final report + slide deck | `scripts/generate_week6_outputs.py` |

Run them all (in order, with logs) via `scripts/run_all_weeks.sh`.

## 5. API

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"question":"Who won Super Bowl 50?",
       "context":"The Denver Broncos defeated the Carolina Panthers 24-10.",
       "model":"distilbert-base-uncased-qa"}'
```

Response includes the exact `answer` span, the containing `answer_sentence`,
a `probability`, and per-sentence `all_scores` for visualisation.

## 6. Training your own QA model

The QA-span trainer is now label-correct. To fine-tune your own extractive QA
checkpoint:

```bash
# quick sanity run (~1-2 min on GPU)
.venv/bin/python scripts/train_qa_fixed.py --train-size 500 --val-size 200 --epochs 1

# larger checkpoint (saved to models/qa_project_fixed/)
.venv/bin/python scripts/train_qa_fixed.py --train-size 5000 --val-size 1000 --epochs 2
```

The checkpoint is written to `models/qa_<output-tag>/` (`model/` + `tokenizer/`),
which is the layout `tests/evaluate_qa.py` and the API understand. To serve it
first, add that directory to `QA_LOCAL_DIRS` in `app/server.py`.

## 7. Evaluation

```bash
.venv/bin/python tests/evaluate_qa.py --n-samples 200 --reference
```

This reports EM / F1 for the project checkpoint and for a reference
SQuAD-tuned model on the same samples, plus a hand-crafted capability battery.
Latest measured numbers:

| Model | EM | F1 |
|---|---|---|
| Reference `distilbert-base-uncased-distilled-squad` (served by default) | 0.625 | 0.802 |
| Corrected project QA checkpoint (`models/qa_project_fixed_large`) | 0.420 | 0.586 |
| Legacy project QA checkpoint (pre-fix) | 0.005 | 0.050 |

The corrected checkpoint was trained with only 5k examples for 3 epochs; the
reference model is still served first because it scores higher. The important
result is that predictions now land in the **context** segment (0/200 inside the
question, versus the legacy checkpoint's pathological behaviour).

## 8. Notes on correctness fixes

- **QA span labels:** `experiments/data_utils.py::tokenize_qa_span` previously
  stored *context-relative* token indices, training the model to point at the
  question. Labels are now absolute token positions.
- **Server model resolution:** the API now resolves local checkpoint
  directories correctly and never silently serves an untrained head.
- **Week 3 persistence:** the fine-tuned sequence classifier is saved to
  `models/seq_clf/` so Week 4 and the API can use it.
- **Streamlit entry point:** `streamlit_app.py` uses the lightweight,
  cloud-safe app in `deploy/hf_space/app.py` (no localhost API, no 87 MB CSV
  parse). The full local dashboard remains at `app/demo.py`.

## 9. Deploying the dashboard online

The app is Streamlit-Cloud ready:

1. Push this repo to GitHub.
2. On <https://share.streamlit.io>, create an app from this repo with main file
   `streamlit_app.py` on branch `main` (pick Python 3.12 in Advanced settings).
3. Ensure `requirements.txt` is present (it is). That file is deliberately
   cloud-minimal (`streamlit`, `torch` CPU wheels, `transformers`, `pandas`,
   `numpy`) so the build fits Community Cloud's limits. The full weekly
   pipeline stack lives in `requirements-full.txt`.
4. On first boot the app downloads the selected QA checkpoint and runs fully
   in-process (no localhost API required).
5. If the app URL redirects to a Streamlit login page, open the app in your
   Streamlit Cloud workspace, go to **Settings → Sharing**, and choose
   **“This app is public and searchable.”** Visibility is inherited from the
   GitHub repo, but the app-level sharing setting overrides it. Use **Reboot**
   from the same menu to pick up the newest commit immediately.

The cloud entry point is intentionally lightweight: it does not import the
FastAPI server or read `data/dataset_analysis.csv`. This keeps Streamlit Cloud
memory use predictable and avoids per-rerun I/O on the 87 MB analysis file.

> The existing app is at
> <https://squadextractivequestionanswersystem.streamlit.app/>. Changing its
> visibility or clicking **Reboot** requires the Streamlit Cloud account that
> owns it. The repo push already triggers an automatic redeploy when the app is
> linked to `main`.
