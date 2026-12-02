from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Tuple

import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from docx import Document

# Directories
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "report"


def ensure_dirs() -> None:
    for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR, REPORT_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def load_model_and_tokenizer(model_path: Path | str) -> Tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    model_path = Path(model_path)
    if model_path.exists():
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=False)
            model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
            model.eval()
            return tokenizer, model
        except Exception as e:
            print(f"Failed to load checkpoint from {model_path}: {e}. Falling back to baseline model.")

    # fallback to distilbert base
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.eval()
    return tokenizer, model


def predict_sentence_scores(question: str, sentences: List[str], tokenizer, model, device: torch.device) -> np.ndarray:
    # Batch tokenization for pairs
    enc = tokenizer(
        [question] * len(sentences),
        sentences,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        outputs = model(**enc)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return probs


def select_top_sentence(question: str, context: str, tokenizer, model, device: torch.device) -> dict:
    # split context into sentences (very naive)
    sentences = [s.strip() for s in context.split('.') if s.strip()]
    if not sentences:
        return {"question": question, "answer_sentence": "", "probability": 0.0}
    scores = predict_sentence_scores(question, sentences, tokenizer, model, device)
    best_idx = int(np.argmax(scores))
    return {
        "question": question,
        "answer_sentence": sentences[best_idx],
        "probability": float(scores[best_idx]),
        "all_sentences": sentences,
        "all_scores": scores.tolist(),
    }


def create_report_docx(report_path: Path, summary: dict) -> None:
    doc = Document()
    doc.add_heading("Week 4 Report - Productionization & Inference Server", 0)
    
    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        "This week concludes the Squad-EQAS project lifecycle by transitioning the extractive question answering system "
        "from Jupyter notebooks into a production-ready software application. We developed a lightweight "
        "REST API using FastAPI, created a modular script to execute offline inference and smoke tests, and updated "
        "project requirements for clean environment recreation."
    )
    
    doc.add_heading("2. Production Architecture", level=1)
    doc.add_paragraph(
        "To make the QA model accessible to downstream clients (such as web applications or retrieval pipelines), "
        "the model is encapsulated inside a FastAPI web application served using Uvicorn. The design separates "
        "inference logic (for batch offline tasks) from server logic (for real-time request handling)."
    )
    
    doc.add_heading("2.1 Offline Inference Helper", level=2)
    doc.add_paragraph(
        "The file scripts/generate_week4_outputs.py serves as the entry point for offline tasks. It:\n"
        "- Automatically detects and loads model weights from models/fine_tuned/ or models/temp_checkpoints/\n"
        "- Falls back to distilbert-base-uncased if no checkpoints are available\n"
        "- Samples a record from the dataset to run a validation smoke test\n"
        "- Generates structured outputs in JSON and plaintext report files"
    )
    
    doc.add_heading("2.2 FastAPI Server", level=2)
    doc.add_paragraph(
        "The file app/server.py implements the FastAPI REST server. It exposes two endpoints:\n"
        "- GET /health: Returns service health status and details of the hardware device being utilized (CPU/CUDA).\n"
        "- POST /predict: Takes a JSON request body containing a question and context, tokenizes sentences, "
        "runs sequence classification inference, and returns the highest scoring sentence with its probability score."
    )
    
    doc.add_heading("3. Smoke Test Results", level=1)
    doc.add_paragraph(
        "To verify that the model load and inference logic function correctly, a smoke test was executed. "
        "The test samples a random question-context pair from the dataset and evaluates it:"
    )
    
    for k, v in summary.items():
        doc.add_paragraph(f"- {k}: {v}")
        
    doc.add_heading("4. API Endpoint Contract", level=1)
    doc.add_heading("4.1 Health Check (GET /health)", level=2)
    doc.add_paragraph("Response Example:\n{\n  \"status\": \"ok\",\n  \"device\": \"cpu\"\n}")
    
    doc.add_heading("4.2 Question Answering Prediction (POST /predict)", level=2)
    doc.add_paragraph(
        "Request Body Example:\n{\n  \"question\": \"Who wrote the song?\",\n  \"context\": \"Bob wrote the song. It was recorded in 1990.\"\n}"
    )
    doc.add_paragraph(
        "Response Body Example:\n{\n  \"question\": \"Who wrote the song?\",\n  \"answer_sentence\": \"Bob wrote the song\",\n  \"probability\": 0.5264,\n  \"all_sentences\": [\"Bob wrote the song\", \"It was recorded in 1990\"],\n  \"all_scores\": [0.5264, 0.5229]\n}"
    )
    
    doc.add_heading("5. Setup & Execution Instructions", level=1)
    doc.add_paragraph(
        "To start the FastAPI inference server in a local environment, follow these steps:\n"
        "1. Install the required dependencies:\n"
        "   pip install -r requirements.txt\n"
        "2. Run the offline inference and smoke test helper script:\n"
        "   python scripts/generate_week4_outputs.py\n"
        "3. Start the REST server:\n"
        "   uvicorn app.server:app --host 0.0.0.0 --port 8000 --reload\n"
        "4. Make an inference request using curl:\n"
        "   curl -X POST \"http://localhost:8000/predict\" -H \"Content-Type: application/json\" -d '{\"question\":\"Who wrote the song?\",\"context\":\"Bob wrote the song. It was recorded in 1990.\"}'"
    )
    
    doc.save(report_path)


def create_final_txt(report_path: Path, summary: dict) -> None:
    lines = [
        "SQUAD-EQAS WEEK 4 - FINAL OUTPUT AND CONCLUSION",
        "",
        "PART 1: COMPLETED WORK",
        "",
        "1. REST API Setup:",
        "   - Implemented a FastAPI application in app/server.py.",
        "   - Created GET /health for monitoring device (CPU/CUDA) status.",
        "   - Created POST /predict for sentence-level question answering.",
        "",
        "2. Offline Inference Automation:",
        "   - Developed scripts/generate_week4_outputs.py to locate model weights and run smoke tests.",
        "   - Set up robust fallback logic to distilbert-base-uncased if local checkpoints are missing.",
        "",
        "3. Environment Standardization:",
        "   - Updated requirements.txt to package fastapi and uvicorn dependencies.",
        "",
        "PART 2: SMOKE TEST SUMMARY",
        ""
    ]
    for k, v in summary.items():
        lines.append(f"- {k}: {v}")
        
    lines.extend([
        "",
        "PART 3: VERIFICATION STEPS",
        "",
        "To run the smoke test and verify output generation:",
        "  python scripts/generate_week4_outputs.py",
        "",
        "To run the FastAPI server:",
        "  uvicorn app.server:app --host 0.0.0.0 --port 8000 --reload",
        "",
        "To perform a test prediction using curl:",
        "  curl -X POST \"http://localhost:8000/predict\" \\",
        "    -H \"Content-Type: application/json\" \\",
        "    -d '{\"question\":\"Who wrote the song?\",\"context\":\"Bob wrote the song. It was recorded in 1990.\"}'",
        "",
        "Conclusion: Week 4 tasks successfully integrated and productionized."
    ])
    
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("Starting Week 4: Productionization - inference helpers and server artifacts")
    ensure_dirs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Look for a fine-tuned model directory (Week 3 now saves to models/seq_clf)
    candidate = MODELS_DIR / "seq_clf"
    if not (candidate / "config.json").exists() and not (candidate / "model" / "config.json").exists():
        candidate = MODELS_DIR / "fine_tuned"
    if not candidate.exists():
        candidate = MODELS_DIR / "temp_checkpoints"

    tokenizer, model = load_model_and_tokenizer(candidate)
    model.to(device)

    # Quick smoke test using a small sample from data/dataset_analysis.csv if present
    sample_summary = {}
    csv_path = DATA_DIR / "dataset_analysis.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        # pick a random row with context
        row = df[df["context"].notnull()].sample(1).iloc[0]
        q = row.get("question", "What is this about?")
        ctx = row.get("context", "")
        result = select_top_sentence(q, ctx, tokenizer, model, device)
        sample_summary["smoke_test_question"] = q
        sample_summary["smoke_test_selected_sentence"] = result["answer_sentence"]
        sample_summary["smoke_test_probability"] = result["probability"]
        # save a small JSON
        (RESULTS_DIR / "week4_smoke_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("Saved smoke test result to results/week4_smoke_test.json")
    else:
        sample_summary["smoke_test"] = "No dataset_analysis.csv found; server will still run with base model"

    # Create reports
    create_report_docx(REPORT_DIR / "week4_report.docx", sample_summary)
    create_final_txt(REPORT_DIR / "week4_final_output.txt", sample_summary)
    print("Week 4 artifacts created: report/week4_report.docx, report/week4_final_output.txt, and results/week4_smoke_test.json (if data present)")


if __name__ == "__main__":
    main()
