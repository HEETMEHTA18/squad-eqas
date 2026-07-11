from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

from config import MODELS_DIR, RESULTS_DIR, MODEL_ZOO
from data_utils import load_squad_raw, prepare_qa_span_examples, tokenize_qa_span, SQuADQADataset, compute_qa_metrics

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_ensemble(
    model_names: list[str] | None = None,
    val_size: int = 500,
) -> dict[str, Any]:
    if model_names is None:
        model_names = list(MODEL_ZOO.keys())[:4]

    print(f"\n{'='*60}")
    print(f"Running Ensemble with models: {model_names}")
    print(f"{'='*60}")

    _, val_raw = load_squad_raw()
    val_examples = prepare_qa_span_examples(val_raw, val_size)

    tokenizer = AutoTokenizer.from_pretrained(model_names[0], use_fast=True)
    val_enc = tokenize_qa_span(val_examples, tokenizer)
    val_dataset = SQuADQADataset(val_enc)

    start_pos = torch.tensor(val_enc["start_positions"])
    end_pos = torch.tensor(val_enc["end_positions"])

    all_start_logits = []
    all_end_logits = []

    for model_name in model_names:
        print(f"  Loading {model_name}...")
        try:
            model = AutoModelForQuestionAnswering.from_pretrained(model_name)
            model.to(device)
            model.eval()

            start_logits_list = []
            end_logits_list = []

            with torch.no_grad():
                for i in range(len(val_dataset)):
                    batch = val_dataset[i]
                    batch = {k: v.unsqueeze(0).to(device) for k, v in batch.items()}
                    if "start_positions" in batch:
                        batch.pop("start_positions")
                    if "end_positions" in batch:
                        batch.pop("end_positions")
                    outputs = model(**batch)
                    start_logits_list.append(outputs.start_logits.cpu())
                    end_logits_list.append(outputs.end_logits.cpu())

            all_start_logits.append(torch.cat(start_logits_list, dim=0))
            all_end_logits.append(torch.cat(end_logits_list, dim=0))

        except Exception as e:
            print(f"  Failed to load {model_name}: {e}")
            continue

        import gc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(all_start_logits) < 2:
        return {"error": "Need at least 2 models for ensemble"}

    # Voting ensemble (average logits)
    avg_start = torch.stack(all_start_logits).mean(dim=0)
    avg_end = torch.stack(all_end_logits).mean(dim=0)

    voting_metrics = compute_qa_metrics(avg_start, avg_end, start_pos, end_pos)
    voting_metrics["method"] = "average_logits"
    voting_metrics["models"] = model_names[:len(all_start_logits)]

    print(f"\nEnsemble (Average Logits) Results:")
    for k, v in voting_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    # Max ensemble
    max_start, _ = torch.stack(all_start_logits).max(dim=0)
    max_end, _ = torch.stack(all_end_logits).max(dim=0)

    max_metrics = compute_qa_metrics(max_start, max_end, start_pos, end_pos)
    max_metrics["method"] = "max_logits"
    max_metrics["models"] = model_names[:len(all_start_logits)]

    print(f"\nEnsemble (Max Logits) Results:")
    for k, v in max_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    # Individual model results for comparison
    individual_results = []
    for i, model_name in enumerate(model_names[:len(all_start_logits)]):
        ind_metrics = compute_qa_metrics(all_start_logits[i], all_end_logits[i], start_pos, end_pos)
        ind_metrics["model"] = model_name
        individual_results.append(ind_metrics)
        print(f"\n  {model_name}: EM={ind_metrics['exact_match']:.4f}")

    results = {
        "ensemble_voting": voting_metrics,
        "ensemble_max": max_metrics,
        "individual": individual_results,
    }

    (RESULTS_DIR / "ensemble_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results
