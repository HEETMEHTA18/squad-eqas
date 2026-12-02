import os
from pathlib import Path
from docx import Document
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

# Directories
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"

def ensure_dirs() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

def create_report_docx(report_path: Path) -> None:
    doc = Document()
    doc.add_heading("Week 6 Report - Final Presentation and Project Evaluation", 0)
    
    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        "This final week of the Squad-EQAS project lifecycle involves project evaluation, presentation preparation, and final summary reporting. "
        "We consolidated all deliverables, documented architectural designs and pipeline evaluations, generated a slide deck for project reviews, "
        "and analyzed system limitations and future development scope."
    )
    
    doc.add_heading("2. Consolidated Weekly Achievements", level=1)
    doc.add_paragraph(
        "Over the 6-week roadmap, the project completed:\n"
        "- Week 1: Environment setup, SQuAD dataset acquisition, EDA text length statistics, and TF-IDF sentence retrieval baseline.\n"
        "- Week 2: TF-IDF feature extraction, Logistic Regression and Linear SVC classifier training, and baseline error evaluations.\n"
        "- Week 3: Fine-tuning DistilBERT sequence classifier utilizing Weighted Cross-Entropy Loss to counter class imbalance.\n"
        "- Week 4: Exposing model inference as REST endpoints via FastAPI and checking startup validations.\n"
        "- Week 5: Constructing an interactive frontend Streamlit dashboard with local fallback support.\n"
        "- Week 6: Writing final slides and consolidated project reports."
    )
    
    doc.add_heading("3. Project Limitations", level=1)
    doc.add_paragraph(
        "Our analysis revealed several limitations in the current pipeline:\n"
        "1. **Sentence Boundary Errors**: Context paragraphs are split naively on the '.' character, which misinterprets abbreviations and decimals.\n"
        "2. **Granularity Bounds**: The classifier operates at the sentence level, highlighting the entire sentence containing the answer instead of extracting the exact span of answer words.\n"
        "3. **Inference Latency**: Running DistilBERT inference on a local CPU takes approximately 0.2 to 0.5 seconds, which may limit performance in high-throughput environments."
    )
    
    doc.add_heading("4. Future Work Scope", level=1)
    doc.add_paragraph(
        "To upgrade the EQAS pipeline in future iterations, we recommend:\n"
        "1. **Token Span Extraction**: Transition to token-level span extraction models (e.g. standard BERT QA models predicting start/end logit positions).\n"
        "2. **Advanced Tokenizer Boundaries**: Integrate NLTK's `sent_tokenize` or spaCy sentence parsers to handle complex punctuation.\n"
        "3. **Model Quantization & Pruning**: Apply PyTorch 8-bit integer quantization (`torch.quantization`) or block pruning to minimize memory size and CPU inference latency.\n"
        "4. **Dockerization**: Containerize both FastAPI and Streamlit services to deploy scale-out clusters behind load balancers."
    )
    
    doc.save(report_path)

def create_final_txt(report_path: Path) -> None:
    lines = [
        "SQUAD-EQAS WEEK 6 - FINAL PRESENTATION AND WRAP-UP SUMMARY",
        "",
        "PART 1: COMPLETED WORK",
        "",
        "1. Presentation Deck (report/presentation.pptx):",
        "   - Created a professional PowerPoint slide deck detailing project metrics, models, and architectures.",
        "",
        "2. Consolidated Project Report (report/final_report.docx):",
        "   - Compiled all weekly milestones (Weeks 1 to 6) into a master project report document.",
        "",
        "3. Future Recommendations & Analysis:",
        "   - Outlined system boundaries, naive sentence tokenizer limitations, and steps to implement BERT span-prediction.",
        "",
        "PART 2: KEY DELIVERABLES GENERATED",
        "  - report/week6_report.docx (viva report)",
        "  - report/week6_final_output.txt (plaintext summary)",
        "  - report/final_report.docx (aggregate master report)",
        "  - report/presentation.pptx (final presentation deck)",
        "",
        "Conclusion: 6-week Squad-EQAS NLP roadmap successfully completed."
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

def create_final_report_docx(report_path: Path) -> None:
    doc = Document()
    doc.add_heading("Squad-EQAS: Final Consolidated NLP Project Report", 0)
    
    doc.add_heading("Project Overview", level=1)
    doc.add_paragraph(
        "This document aggregates the objectives, features, models, evaluations, and findings compiled over the "
        "6-week development roadmap for the Stanford Question Answering Dataset (SQuAD) Extractive Question Answering System (Squad-EQAS)."
    )
    
    doc.add_heading("1. Exploratory Data Analysis & Text Stats (Week 1)", level=1)
    doc.add_paragraph(
        "We collected context, question, and answer samples from SQuAD, analyzing character and token lengths. "
        "SQuAD paragraphs average 110-150 words, while answers are dense (1-3 words). A basic TF-IDF sentence "
        "similarity retrieval pipeline achieved a baseline accuracy of 51% in selecting the sentence containing the answer."
    )
    
    doc.add_heading("2. Classical Machine Learning Baseline (Week 2)", level=1)
    doc.add_paragraph(
        "We extracted TF-IDF n-gram feature vectors and trained Logistic Regression and Linear Support Vector Machine "
        "classifiers to perform binary classification (predicting answer presence). Both models achieved ~78-79% overall "
        "accuracy, but suffered from class imbalance, yielding high false positive rates due to vocabulary overlaps."
    )
    
    doc.add_heading("3. Contextual Transformers & Fine-Tuning (Week 3)", level=1)
    doc.add_paragraph(
        "We fine-tuned a pretrained DistilBERT sequence classifier on sequence pairs. To address class imbalance, "
        "we integrated a Weighted Cross-Entropy Loss function. This yielded a major boost in recall and precision, "
        "successfully mapping contextual semantics and resolving synonym ambiguities that confused classical TF-IDF models."
    )
    
    doc.add_heading("4. FastAPI REST Server Integration (Week 4)", level=1)
    doc.add_paragraph(
        "The model inference code was productionized into a FastAPI app served via Uvicorn. The REST API exposes GET `/health` "
        "for diagnostics and POST `/predict` for extracting matching sentences from question and context payloads. "
        "We integrated model load fail-safes and automated startup polling validations."
    )
    
    doc.add_heading("5. Streamlit Dashboard GUI Application (Week 5)", level=1)
    doc.add_paragraph(
        "We developed a frontend Streamlit dashboard (`app/demo.py`) that communicates with the FastAPI server. "
        "To ensure continuous service, the UI automatically falls back to in-process local PyTorch inference "
        "if the REST API server is offline. It also renders text highlight markings and charts showing score distributions."
    )
    
    doc.add_heading("6. Final Evaluation & Recommendations (Week 6)", level=1)
    doc.add_paragraph(
        "The pipeline transition from Jupyter notebook code into structured APIs and dashboards demonstrates "
        "production readiness. In future iterations, we recommend upgrading to NLTK tokenizers and implementing "
        "BERT token-span prediction models (extracting words rather than sentences) to achieve maximum QA granularity."
    )
    
    doc.save(report_path)

def create_presentation_pptx(pptx_path: Path) -> None:
    prs = Presentation()
    
    # Color palette
    navy = RGBColor(30, 61, 89)
    yellow = RGBColor(255, 193, 59)
    gray = RGBColor(100, 100, 100)
    white = RGBColor(255, 255, 255)
    
    # Slide 1: Title Slide (Blank Layout)
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Title text box
    tb = slide.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(8.0), Inches(2.0))
    tf = tb.text_frame
    p = tf.add_paragraph()
    p.text = "Squad-EQAS: Extractive QA Pipeline"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = navy
    
    p2 = tf.add_paragraph()
    p2.text = "6-Week NLP Project Presentation"
    p2.font.size = Pt(24)
    p2.font.color.rgb = yellow
    
    # Slide 2: Project Overview
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "1. Project Overview & Architecture"
    tf = slide.placeholders[1].text_frame
    tf.text = "Goal: Build a high-performance sentence-level Extractive QA pipeline"
    p = tf.add_paragraph()
    p.text = "- Dataset: Stanford Question Answering Dataset (SQuAD)"
    p = tf.add_paragraph()
    p.text = "- Design: Binary classification predicting answer presence in context sentences"
    p = tf.add_paragraph()
    p.text = "- Flow: SQuAD EDA -> Classical ML -> Contextual Transformers -> FastAPI Service -> Streamlit Dashboard"
    
    # Slide 3: EDA & Classical Baselines
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "2. EDA & Classical ML Models (Weeks 1-2)"
    tf = slide.placeholders[1].text_frame
    tf.text = "Establishing Baselines using TF-IDF and Linear Models"
    p = tf.add_paragraph()
    p.text = "- Context Paragraph length averages 110-150 words; Answers average 1-3 words."
    p = tf.add_paragraph()
    p.text = "- Logistic Regression and Linear Support Vector Machine (SVC) achieve ~78% accuracy."
    p = tf.add_paragraph()
    p.text = "- Limitation: TF-IDF n-grams cannot resolve synonyms and generate high False Positives."
    
    # Slide 4: Contextual Transformer Fine-Tuning
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "3. Contextual Transformers (Week 3)"
    tf = slide.placeholders[1].text_frame
    tf.text = "Fine-Tuning DistilBERT Sequence Classifier"
    p = tf.add_paragraph()
    p.text = "- Sequence Classifier trained on concatenated (Question, Context Sentence) pairs."
    p = tf.add_paragraph()
    p.text = "- Implemented Weighted Cross-Entropy Loss to counter severe class imbalance (only 18% positive samples)."
    p = tf.add_paragraph()
    p.text = "- Significant F1-score & ROC-AUC improvement: successfully resolved synonym-based False Negatives."
    
    # Slide 5: FastAPI Production Server
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "4. FastAPI Productionization (Week 4)"
    tf = slide.placeholders[1].text_frame
    tf.text = "Deploying Model Inference as Asynchronous REST Web Service"
    p = tf.add_paragraph()
    p.text = "- Framework: FastAPI served with Uvicorn backend."
    p = tf.add_paragraph()
    p.text = "- GET /health: Exposes device (CPU/GPU) diagnostics and health stats."
    p = tf.add_paragraph()
    p.text = "- POST /predict: Processes JSON question-context payloads and returns predicted sentences."
    p = tf.add_paragraph()
    p.text = "- Fallback Setup: Gracefully loads base DistilBERT if checkpoints are missing."
    
    # Slide 6: Streamlit Interactive Client
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "5. Streamlit Dashboard GUI Client (Week 5)"
    tf = slide.placeholders[1].text_frame
    tf.text = "Interactive Graphical Interface for End Users"
    p = tf.add_paragraph()
    p.text = "- Provides side-by-side text-areas for context document and question."
    p = tf.add_paragraph()
    p.text = "- Features: Highlights answer text directly, and plots confidence score distribution."
    p = tf.add_paragraph()
    p.text = "- Resiliency: Automatic fallback to local in-process PyTorch inference if the server API is offline."
    
    # Slide 7: Limitations & Future Scope
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "6. Limitations & Future Scope (Week 6)"
    tf = slide.placeholders[1].text_frame
    tf.text = "Strategic Roadmap for Squad-EQAS Upgrades"
    p = tf.add_paragraph()
    p.text = "- Limitation: Naive sentence splitting boundaries and sentence-level granularity."
    p = tf.add_paragraph()
    p.text = "- Token Span Extraction: Upgrade to BERT token-span output layers predicting word start/end bounds."
    p = tf.add_paragraph()
    p.text = "- Semantic Boundaries: Integrate NLTK sent_tokenize or spaCy dependency boundary parsers."
    p = tf.add_paragraph()
    p.text = "- Scaling: Dockerize services, quantize weights to 8-bit integer, and scale behind load balancers."
    
    prs.save(str(pptx_path))

def main() -> None:
    print("Starting Week 6 presentation and final report generation...")
    ensure_dirs()
    create_report_docx(REPORT_DIR / "week6_report.docx")
    create_final_txt(REPORT_DIR / "week6_final_output.txt")
    create_final_report_docx(REPORT_DIR / "final_report.docx")
    create_presentation_pptx(REPORT_DIR / "presentation.pptx")
    print("Week 6 deliverables successfully created in report/ directory!")

if __name__ == "__main__":
    main()
