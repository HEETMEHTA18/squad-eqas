from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RESULTS_DIR, REPORT_DIR, MODEL_ZOO, GENERATIVE_MODELS


def add_table_from_df(doc: Document, df: pd.DataFrame, caption: str = "") -> None:
    if caption:
        p = doc.add_paragraph()
        run = p.add_run(caption)
        run.bold = True
        run.font.size = Pt(11)

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Light Shading Accent 1"
    hdr = table.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr[i].text = str(col)

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, col in enumerate(df.columns):
            val = row[col]
            if isinstance(val, float):
                cells[i].text = f"{val:.4f}"
            else:
                cells[i].text = str(val)


def generate_full_report() -> None:
    doc = Document()

    title = doc.add_heading("Squad-EQAS: Comprehensive Experiment Report", 0)
    doc.add_paragraph("Automatically generated from all experiment results.")

    doc.add_heading("1. Experiment Overview", level=1)
    doc.add_paragraph(
        "This report aggregates results from 10 experiment categories:\n"
        "1. QA Span Prediction on all encoder models (BERT, RoBERTa, ALBERT, ELECTRA, DeBERTa, XLNet, DistilBERT)\n"
        "2. Hyperparameter Sweep across learning rates, batch sizes, epochs\n"
        "3. K-Fold Cross-Validation for robustness estimation\n"
        "4. Generative QA with T5, BART, Pegasus\n"
        "5. Retrieval-Augmented Generation (RAG)\n"
        "6. Ablation Study (feature importance)\n"
        "7. Inference Benchmarking (latency, throughput, ONNX, quantization)\n"
        "8. Ensemble Methods (voting, max)\n"
        "9. Advanced Evaluation (question types, context lengths, BERTScore)\n"
        "10. All models compared across standard QA metrics"
    )

    # 1. All models QA span
    doc.add_heading("2. All Models - QA Span Prediction", level=1)
    qa_path = RESULTS_DIR / "experiment_all_models_qa_span.csv"
    if qa_path.exists():
        df = pd.read_csv(qa_path)
        add_table_from_df(doc, df, "Table: QA Span Prediction results across all encoder models")
        best = df.loc[df["exact_match"].idxmax()] if "exact_match" in df.columns else None
        if best is not None:
            doc.add_paragraph(
                f"Best model: {best.get('model', 'N/A')} with EM = {best.get('exact_match', 0):.4f}"
            )
    else:
        doc.add_paragraph("Results not yet generated. Run step 1 first.")

    # 2. Hyperparameter sweep
    doc.add_heading("3. Hyperparameter Sweep", level=1)
    sweep_path = RESULTS_DIR / "experiment_hyperparameter_sweep.csv"
    if sweep_path.exists():
        df = pd.read_csv(sweep_path)
        add_table_from_df(doc, df.head(20), "Table: Hyperparameter sweep results (top 20 rows)")
        doc.add_paragraph(f"Total sweep runs: {len(df)}")
        if "exact_match" in df.columns and "model" in df.columns:
            best_idx = df["exact_match"].idxmax()
            best_row = df.loc[best_idx]
            doc.add_paragraph(
                f"Best configuration: {best_row.get('model', 'N/A')} with "
                f"EM={best_row.get('exact_match', 0):.4f}"
            )
    else:
        doc.add_paragraph("Results not yet generated. Run step 2 first.")

    # 3. K-Fold
    doc.add_heading("4. K-Fold Cross Validation", level=1)
    kfold_path = RESULTS_DIR / "experiment_kfold.csv"
    if kfold_path.exists():
        df = pd.read_csv(kfold_path)
        add_table_from_df(doc, df, "Table: K-Fold results")
        summary = df.groupby("model").agg(
            mean_em=("exact_match", "mean"),
            std_em=("exact_match", "std"),
            mean_time=("train_time_seconds", "mean"),
        ).reset_index()
        add_table_from_df(doc, summary, "Table: K-Fold summary per model")
    else:
        doc.add_paragraph("Results not yet generated. Run step 3 first.")

    # 4. Generative QA
    doc.add_heading("5. Generative QA", level=1)
    gen_path = RESULTS_DIR / "experiment_generative_qa.csv"
    if gen_path.exists():
        df = pd.read_csv(gen_path)
        add_table_from_df(doc, df, "Table: Generative QA results (T5, BART, Pegasus)")
    else:
        doc.add_paragraph("Results not yet generated. Run step 4 first.")

    # 5. RAG
    doc.add_heading("6. RAG Pipeline", level=1)
    rag_path = RESULTS_DIR / "experiment_rag.csv"
    if rag_path.exists():
        df = pd.read_csv(rag_path)
        add_table_from_df(doc, df, "Table: RAG pipeline results")
    else:
        doc.add_paragraph("Results not yet generated. Run step 5 first.")

    # 6. Ablation
    doc.add_heading("7. Ablation Study", level=1)
    ablation_path = RESULTS_DIR / "ablation_study.csv"
    if ablation_path.exists():
        df = pd.read_csv(ablation_path)
        add_table_from_df(doc, df, "Table: Feature ablation results (Logistic Regression)")
    else:
        doc.add_paragraph("Results not yet generated. Run step 6 first.")

    # 7. Inference Benchmark
    doc.add_heading("8. Inference Benchmarking", level=1)
    bench_path = RESULTS_DIR / "inference_benchmark.csv"
    if bench_path.exists():
        df = pd.read_csv(bench_path)
        add_table_from_df(doc, df, "Table: Inference latency and throughput")
        best_throughput = df.loc[df["throughput_per_sec"].idxmax()] if "throughput_per_sec" in df.columns else None
        if best_throughput is not None:
            doc.add_paragraph(
                f"Fastest model: {best_throughput.get('model', 'N/A')} at "
                f"seq_len={best_throughput.get('seq_length', 'N/A')} "
                f"({best_throughput.get('throughput_per_sec', 0)} infer/s)"
            )

    # ONNX benchmark
    onnx_path = RESULTS_DIR / "inference_benchmark_onnx.csv"
    if onnx_path.exists():
        df = pd.read_csv(onnx_path)
        add_table_from_df(doc, df, "Table: ONNX Runtime inference benchmark")

    quant_path = RESULTS_DIR / "inference_benchmark_quantized.csv"
    if quant_path.exists():
        df = pd.read_csv(quant_path)
        add_table_from_df(doc, df, "Table: Dynamic quantization benchmark")

    # 8. Ensemble
    doc.add_heading("9. Ensemble Methods", level=1)
    ensemble_path = RESULTS_DIR / "ensemble_results.json"
    if ensemble_path.exists():
        data = json.loads(ensemble_path.read_text(encoding="utf-8"))
        doc.add_paragraph(f"Ensemble voting EM: {data.get('ensemble_voting', {}).get('exact_match', 'N/A')}")
        doc.add_paragraph(f"Ensemble max EM: {data.get('ensemble_max', {}).get('exact_match', 'N/A')}")
        for ind in data.get("individual", []):
            doc.add_paragraph(
                f"  Individual - {ind.get('model', 'N/A')}: EM={ind.get('exact_match', 0):.4f}"
            )
    else:
        doc.add_paragraph("Results not yet generated. Run step 8 first.")

    # 9. Advanced Evaluation
    doc.add_heading("10. Advanced Evaluation", level=1)
    adv_path = RESULTS_DIR / "advanced_evaluation.json"
    if adv_path.exists():
        data = json.loads(adv_path.read_text(encoding="utf-8"))
        overall = data.get("overall", {})
        doc.add_paragraph(f"Overall EM: {overall.get('exact_match', 'N/A')}")
        doc.add_paragraph(f"Overall F1: {overall.get('f1', 'N/A')}")

        doc.add_heading("10.1 By Question Type", level=2)
        for q_type, metrics in data.get("by_question_type", {}).items():
            doc.add_paragraph(f"  {q_type}: EM={metrics.get('exact_match', 0):.4f}, F1={metrics.get('f1', 0):.4f}, N={metrics.get('count', 0)}")

        doc.add_heading("10.2 By Context Length", level=2)
        for bucket, metrics in data.get("by_context_length", {}).items():
            doc.add_paragraph(f"  {bucket}: EM={metrics.get('exact_match', 0):.4f}, F1={metrics.get('f1', 0):.4f}, N={metrics.get('count', 0)}")

        if "bertscore" in data:
            bs = data["bertscore"]
            doc.add_paragraph(f"BERTScore: P={bs.get('precision', 0):.4f}, R={bs.get('recall', 0):.4f}, F1={bs.get('f1', 0):.4f}")
    else:
        doc.add_paragraph("Results not yet generated. Run step 9 first.")

    # 11. Model Zoo Summary
    doc.add_heading("11. Model Zoo Summary", level=1)
    doc.add_paragraph(f"Encoder models tested: {len(MODEL_ZOO)}")
    for name, cfg in MODEL_ZOO.items():
        doc.add_paragraph(f"  {name}: {cfg['params']:,} params - {cfg['description']}", style="List Bullet")

    doc.add_paragraph(f"Generative models tested: {len(GENERATIVE_MODELS)}")
    for name, cfg in GENERATIVE_MODELS.items():
        doc.add_paragraph(f"  {name}: {cfg['params']:,} params - {cfg['description']}", style="List Bullet")

    # Save
    report_path = REPORT_DIR / "comprehensive_experiment_report.docx"
    doc.save(str(report_path))
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    generate_full_report()
