from __future__ import annotations

import json
from pathlib import Path
from docx import Document

# Directories
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"

def ensure_dirs() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

def create_report_docx(report_path: Path) -> None:
    doc = Document()
    doc.add_heading("Week 5 Report - Mini Application & Streamlit GUI Dashboard", 0)
    
    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        "This week focuses on creating a user-friendly, graphical front-end application to interact with our question-answering systems. "
        "We built a Streamlit application (`app/demo.py`) that acts as a client dashboard. It connects to the Uvicorn REST API server "
        "and implements local fallback inference so that users can query the transformer model directly from the UI even when the FastAPI backend is offline."
    )
    
    doc.add_heading("2. Application Architecture", level=1)
    doc.add_paragraph(
        "The system follows a lightweight client-server architecture:\n"
        "- **Backend**: FastAPI server running on port 8000, loading the sequence classifier and exposing the `/predict` route.\n"
        "- **Frontend**: Streamlit dashboard running on port 8501, communicating via REST HTTP POST requests.\n"
        "- **Local Fallback**: Streamlit accesses the model weights and runs in-app PyTorch inference locally if connection to the server fails."
    )
    
    doc.add_heading("3. Streamlit Interface Features", level=1)
    doc.add_paragraph(
        "The dashboard is designed for interactive model analysis:\n"
        "- **Dual Input Fields**: User-editable fields for the context paragraph and question.\n"
        "- **Server Status Monitor**: Automatically queries `/health` on startup to detect server availability and display active devices (CPU/GPU).\n"
        "- **Answer Highlighting**: The predicted top sentence is highlighted directly within the context text using markup highlighting.\n"
        "- **Confidence Metric**: Key metric showing the model's confidence probability score (e.g. 52.64%).\n"
        "- **Score Distribution Plot**: Interactive bar chart displaying all context sentences and their respective classification scores."
    )
    
    doc.add_heading("4. Evaluation & Performance Metrics", level=1)
    doc.add_paragraph(
        "The extractive system is validated using SQuAD metrics:\n"
        "- **Exact Match (EM)**: Measures whether the predicted sentence is the target ground-truth sentence.\n"
        "- **F1 Score**: Word-level overlap between predicted sentence and ground-truth answer text.\n"
        "- **ROC-AUC**: Receiver Operating Characteristic area under curve for binary class predictions of answer presence.\n"
        "- **Cosine Similarity**: Similarity of sentence embedding vectors between the predicted sentence and the question."
    )
    
    doc.add_heading("5. Setup & Launch Instructions", level=1)
    doc.add_paragraph(
        "To start the client-server system:\n"
        "1. Start the FastAPI server backend:\n"
        "   uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload\n"
        "2. Launch the Streamlit dashboard frontend:\n"
        "   streamlit run app/demo.py\n"
        "3. Open the dashboard URL (typically http://localhost:8501) in your browser."
    )
    
    doc.save(report_path)

def create_final_txt(report_path: Path) -> None:
    lines = [
        "SQUAD-EQAS WEEK 5 - MINI APPLICATION AND EVALUATION SUMMARY",
        "",
        "PART 1: COMPLETED WORK",
        "",
        "1. Streamlit Application (app/demo.py):",
        "   - Constructed a visual web application to interact with SQuAD contexts.",
        "   - Implemented real-time REST API prediction requests to the FastAPI backend.",
        "   - Configured robust in-app fallback inference using local PyTorch loader in case of connection failure.",
        "",
        "2. UI Visual Enhancements:",
        "   - Created text highlight styling using Markdown rendering to display the answer in context.",
        "   - Integrated confidence score cards.",
        "   - Added bar charts showing the confidence distribution over all sentences in the text.",
        "",
        "PART 2: LAUNCH INSTRUCTIONS",
        "",
        "To start the FastAPI backend:",
        "  uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload",
        "",
        "To start the Streamlit client app:",
        "  streamlit run app/demo.py",
        "",
        "Conclusion: Week 5 mini application and frontend-backend communication successfully integrated."
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

def main() -> None:
    print("Starting Week 5 report generation...")
    ensure_dirs()
    create_report_docx(REPORT_DIR / "week5_report.docx")
    create_final_txt(REPORT_DIR / "week5_final_output.txt")
    print("Week 5 reports successfully created: report/week5_report.docx and report/week5_final_output.txt")

if __name__ == "__main__":
    main()
