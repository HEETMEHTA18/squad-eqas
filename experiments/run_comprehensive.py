from __future__ import annotations

"""
Squad-EQAS Comprehensive Experiment Runner

Orchestrates all experiments: model zoo training, hyperparameter sweeps,
K-fold cross-validation, generative QA, RAG, ablation, inference benchmarking,
ensemble methods, and advanced evaluation.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    MODEL_ZOO,
    GENERATIVE_MODELS,
    RAG_MODELS,
    RESULTS_DIR,
    HPARAM_GRID,
    HPARAM_DEFAULT,
)
from data_utils import load_squad_raw, prepare_qa_span_examples


def print_banner(title: str) -> None:
    print(f"\n{'#'*70}")
    print(f"# {title}")
    print(f"{'#'*70}\n")


def step_1_qa_span_all_models(
    sample_sizes: dict[str, int] | None = None,
    quick: bool = False,
) -> list[dict[str, Any]]:
    from qa_span_trainer import train_qa_span

    print_banner("STEP 1: QA Span Prediction - All Encoder Models")

    if sample_sizes is None:
        if quick:
            sample_sizes = {"train": 500, "val": 200}
        else:
            sample_sizes = {"train": 5000, "val": 1000}

    all_results = []
    for model_name in MODEL_ZOO:
        try:
            metrics = train_qa_span(
                model_name,
                train_size=sample_sizes["train"],
                val_size=sample_sizes["val"],
            )
            all_results.append(metrics)
        except Exception as e:
            print(f"  FAILED {model_name}: {e}")
            all_results.append({"model": model_name, "error": str(e)})

    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_DIR / "experiment_all_models_qa_span.csv", index=False)
    print(f"\nSaved: results/experiment_all_models_qa_span.csv")
    return all_results


def step_2_hyperparameter_sweep(quick: bool = False) -> list[dict[str, Any]]:
    from qa_span_trainer import hyperparameter_sweep

    print_banner("STEP 2: Hyperparameter Sweep")

    models_to_sweep = list(MODEL_ZOO.keys())[:3] if quick else list(MODEL_ZOO.keys())[:5]
    train_size = 1000 if quick else 2000
    val_size = 300 if quick else 500

    all_results = []
    for model_name in models_to_sweep:
        try:
            results = hyperparameter_sweep(model_name, train_size=train_size, val_size=val_size)
            all_results.extend(results)
        except Exception as e:
            print(f"  Sweep FAILED for {model_name}: {e}")

    combined = pd.DataFrame(all_results)
    combined.to_csv(RESULTS_DIR / "experiment_hyperparameter_sweep.csv", index=False)
    print(f"\nSaved: results/experiment_hyperparameter_sweep.csv")
    return all_results


def step_3_kfold(quick: bool = False) -> list[dict[str, Any]]:
    from qa_span_trainer import kfold_train_qa_span

    print_banner("STEP 3: K-Fold Cross Validation")

    models_to_fold = list(MODEL_ZOO.keys())[:2] if quick else list(MODEL_ZOO.keys())[:4]
    k = 3 if quick else 5
    total = 1500 if quick else 6000

    all_results = []
    for model_name in models_to_fold:
        try:
            results = kfold_train_qa_span(model_name, total_samples=total, k=k)
            all_results.extend(results)
        except Exception as e:
            print(f"  K-fold FAILED for {model_name}: {e}")

    combined = pd.DataFrame(all_results)
    combined.to_csv(RESULTS_DIR / "experiment_kfold.csv", index=False)
    print(f"\nSaved: results/experiment_kfold.csv")
    return all_results


def step_4_generative_qa(quick: bool = False) -> list[dict[str, Any]]:
    from generative_qa import train_generative_qa

    print_banner("STEP 4: Generative QA (T5, BART, Pegasus)")

    models_to_run = list(GENERATIVE_MODELS.keys())[:2] if quick else list(GENERATIVE_MODELS.keys())
    train_size = 500 if quick else 3000
    val_size = 100 if quick else 500

    all_results = []
    for model_name in models_to_run:
        try:
            metrics = train_generative_qa(model_name, train_size=train_size, val_size=val_size)
            all_results.append(metrics)
        except Exception as e:
            print(f"  FAILED {model_name}: {e}")
            all_results.append({"model": model_name, "error": str(e)})

    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_DIR / "experiment_generative_qa.csv", index=False)
    print(f"\nSaved: results/experiment_generative_qa.csv")
    return all_results


def step_5_rag_pipeline(quick: bool = False) -> list[dict[str, Any]]:
    from rag_pipeline import run_rag_pipeline

    print_banner("STEP 5: RAG Pipeline")

    val_size = 50 if quick else 200
    all_results = []
    for model_name in RAG_MODELS:
        try:
            metrics = run_rag_pipeline(model_name, val_size=val_size)
            all_results.append(metrics)
        except Exception as e:
            print(f"  FAILED {model_name}: {e}")
            all_results.append({"model": model_name, "error": str(e)})

    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_DIR / "experiment_rag.csv", index=False)
    return all_results


def step_6_ablation() -> dict[str, Any]:
    from ablation_study import run_ablation_study

    print_banner("STEP 6: Ablation Study")
    return run_ablation_study()


def step_7_inference_benchmark(quick: bool = False) -> list[dict[str, Any]]:
    from inference_benchmark import benchmark_inference

    print_banner("STEP 7: Inference Benchmarking")

    models = list(MODEL_ZOO.keys())[:3] if quick else list(MODEL_ZOO.keys())
    runs = 10 if quick else 50
    return benchmark_inference(model_names=models, num_runs=runs)


def step_8_ensemble(quick: bool = False) -> dict[str, Any]:
    from ensemble import run_ensemble

    print_banner("STEP 8: Ensemble Methods")

    model_names = list(MODEL_ZOO.keys())[:3] if quick else list(MODEL_ZOO.keys())[:4]
    val_size = 100 if quick else 500
    return run_ensemble(model_names=model_names, val_size=val_size)


def step_9_advanced_eval(quick: bool = False) -> dict[str, Any]:
    from advanced_eval import advanced_evaluation

    print_banner("STEP 9: Advanced Evaluation")

    val_size = 200 if quick else 1000
    model_name = list(MODEL_ZOO.keys())[0]
    return advanced_evaluation(model_name=model_name, val_size=val_size)


def step_10_generate_report() -> None:
    from generate_report import generate_full_report

    print_banner("STEP 10: Generating Comprehensive Report")
    generate_full_report()


def main() -> None:
    parser = argparse.ArgumentParser(description="Squad-EQAS Comprehensive Experiments")
    parser.add_argument("--step", type=int, default=0, help="Run specific step (1-10) or 0 for all")
    parser.add_argument("--quick", action="store_true", help="Quick mode (reduced samples/models)")
    parser.add_argument("--skip", type=int, nargs="+", default=[], help="Steps to skip")
    args = parser.parse_args()

    steps = {
        1: ("QA Span - All Models", lambda: step_1_qa_span_all_models(quick=args.quick)),
        2: ("Hyperparameter Sweep", lambda: step_2_hyperparameter_sweep(quick=args.quick)),
        3: ("K-Fold Cross Validation", lambda: step_3_kfold(quick=args.quick)),
        4: ("Generative QA", lambda: step_4_generative_qa(quick=args.quick)),
        5: ("RAG Pipeline", lambda: step_5_rag_pipeline(quick=args.quick)),
        6: ("Ablation Study", lambda: step_6_ablation()),
        7: ("Inference Benchmarking", lambda: step_7_inference_benchmark(quick=args.quick)),
        8: ("Ensemble Methods", lambda: step_8_ensemble(quick=args.quick)),
        9: ("Advanced Evaluation", lambda: step_9_advanced_eval(quick=args.quick)),
        10: ("Generate Report", lambda: step_10_generate_report()),
    }

    if args.step:
        if args.step in steps:
            name, func = steps[args.step]
            print_banner(f"Running Step {args.step}: {name}")
            func()
        else:
            print(f"Invalid step {args.step}. Choose from {list(steps.keys())}")
        return

    overall_log = {"start_time": time.time(), "steps": {}}

    for step_num, (name, func) in steps.items():
        if step_num in args.skip:
            print(f"Skipping Step {step_num}: {name}")
            continue
        step_start = time.time()
        print_banner(f"Step {step_num}: {name}")
        try:
            result = func()
            overall_log["steps"][name] = {
                "status": "completed",
                "duration_seconds": round(time.time() - step_start, 2),
            }
        except Exception as e:
            print(f"\n  STEP {step_num} FAILED: {e}")
            overall_log["steps"][name] = {
                "status": "failed",
                "error": str(e),
                "duration_seconds": round(time.time() - step_start, 2),
            }

    overall_log["total_duration_seconds"] = round(time.time() - overall_log["start_time"], 2)
    (RESULTS_DIR / "experiment_log.json").write_text(
        json.dumps(overall_log, indent=2), encoding="utf-8"
    )

    print(f"\n{'='*60}")
    print(f"ALL EXPERIMENTS COMPLETE")
    print(f"Total time: {overall_log['total_duration_seconds']:.2f}s ({overall_log['total_duration_seconds']/3600:.2f}h)")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
