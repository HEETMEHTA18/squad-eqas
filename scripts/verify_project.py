"""Verify that every weekly deliverable and servable model exists.

This is a fast, read-only health check for the whole project. It does not load
the transformer weights (use scripts/start_services.sh + /health for that), so
it is safe to run while other work is in progress.

Usage:
    .venv/bin/python scripts/verify_project.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECKS: list[tuple[str, Path]] = [
    # Week 1
    ("Week 1 dataset CSV", ROOT / "data" / "dataset_analysis.csv"),
    ("Week 1 statistics JSON", ROOT / "data" / "dataset_statistics.json"),
    ("Week 1 report", ROOT / "report" / "week1_report.docx"),
    ("Week 1 question plot", ROOT / "results" / "question_length_plot.png"),
    ("Week 1 context plot", ROOT / "results" / "context_length_plot.png"),
    ("Week 1 answer plot", ROOT / "results" / "answer_length_plot.png"),
    ("Week 1 word frequency plot", ROOT / "results" / "top_frequent_words.png"),
    # Week 2
    ("Week 2 metrics", ROOT / "results" / "classical_ml_comparison.csv"),
    ("Week 2 LR confusion matrix", ROOT / "results" / "confusion_matrix_lr.png"),
    ("Week 2 SVC confusion matrix", ROOT / "results" / "confusion_matrix_svc.png"),
    ("Week 2 error examples", ROOT / "results" / "error_examples.json"),
    ("Week 2 report", ROOT / "report" / "week2_report.docx"),
    # Week 3
    ("Week 3 transformer results", ROOT / "results" / "model_comparison_updated.csv"),
    ("Week 3 transformer confusion matrix", ROOT / "results" / "confusion_matrix_transformer.png"),
    ("Week 3 loss curve", ROOT / "results" / "training_loss_curve.png"),
    ("Week 3 saved model", ROOT / "models" / "seq_clf" / "config.json"),
    ("Week 3 saved tokenizer", ROOT / "models" / "seq_clf" / "tokenizer_config.json"),
    ("Week 3 report", ROOT / "report" / "week3_report.docx"),
    # Week 4
    ("Week 4 smoke test", ROOT / "results" / "week4_smoke_test.json"),
    ("Week 4 report", ROOT / "report" / "week4_report.docx"),
    ("FastAPI server", ROOT / "app" / "server.py"),
    # Week 5
    ("Week 5 Streamlit app", ROOT / "app" / "demo.py"),
    ("Week 5 report", ROOT / "report" / "week5_report.docx"),
    # Week 6
    ("Week 6 final report", ROOT / "report" / "final_report.docx"),
    ("Week 6 presentation", ROOT / "report" / "presentation.pptx"),
    ("Week 6 report", ROOT / "report" / "week6_report.docx"),
    # Serving
    ("Reference QA weights", ROOT / "models" / "qa_reference_distilbert_squad" / "model" / "config.json"),
    ("Reference QA tokenizer", ROOT / "models" / "qa_reference_distilbert_squad" / "tokenizer" / "tokenizer_config.json"),
    ("Corrected project QA weights", ROOT / "models" / "qa_project_fixed_large" / "model" / "config.json"),
    ("Streamlit Cloud entry point", ROOT / "streamlit_app.py"),
    ("Streamlit config", ROOT / ".streamlit" / "config.toml"),
    ("Start script", ROOT / "scripts" / "start_services.sh"),
]


def check_dataset() -> list[str]:
    problems: list[str] = []
    path = ROOT / "data" / "dataset_analysis.csv"
    if not path.exists():
        return ["dataset CSV missing"]
    with path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
        rows = sum(1 for _ in f)
    if rows < 90_000:
        problems.append(f"dataset has only {rows} rows (expected ~98k)")
    for col in ("question", "context", "answer_text", "answer_start", "split"):
        if col not in header:
            problems.append(f"dataset missing column: {col}")
    return problems


def check_metrics() -> list[str]:
    problems: list[str] = []
    metrics = ROOT / "results" / "model_comparison_updated.csv"
    if metrics.exists():
        with metrics.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) < 3:
            problems.append("model_comparison_updated.csv has fewer than 3 models")
        transformer = [r for r in rows if "Transformer" in r.get("Model", "")]
        if transformer and float(transformer[0].get("F1", 0) or 0) < 0.5:
            problems.append("transformer F1 is below 0.5")
    return problems


def check_stats() -> list[str]:
    path = ROOT / "data" / "dataset_statistics.json"
    if not path.exists():
        return []
    try:
        stats = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"dataset_statistics.json invalid: {exc}"]
    if stats.get("total_samples", 0) < 90_000:
        return [f"statistics total_samples={stats.get('total_samples')} (expected ~98k)"]
    return []


def main() -> int:
    print(f"Verifying Squad-EQAS deliverables under {ROOT}\n")
    missing = 0
    for label, path in CHECKS:
        ok = path.exists()
        if not ok:
            missing += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<32} {path.relative_to(ROOT)}")

    problems = check_dataset() + check_stats() + check_metrics()

    print("\nContent checks:")
    if problems:
        for p in problems:
            print(f"  [FAIL] {p}")
    else:
        print("  [PASS] dataset, statistics, and metrics look sane")

    failed = missing + len(problems)
    print(f"\nResult: {'ALL CHECKS PASSED' if failed == 0 else f'{failed} issue(s) found'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
