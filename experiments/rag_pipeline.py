from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    RagTokenizer,
    RagRetriever,
    RagTokenForGeneration,
    RagSequenceForGeneration,
)

from config import MODELS_DIR, RESULTS_DIR
from data_utils import load_squad_raw, prepare_generative_examples

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_rag_pipeline(
    model_name: str = "facebook/rag-token-base",
    val_size: int = 200,
) -> dict[str, Any]:
    print(f"\n{'='*60}")
    print(f"Running RAG Pipeline: {model_name}")
    print(f"{'='*60}")

    _, val_raw = load_squad_raw()
    val_examples = prepare_generative_examples(val_raw, val_size)

    tokenizer = RagTokenizer.from_pretrained(model_name)
    retriever = RagRetriever.from_pretrained(model_name, index_name="exact", use_dummy_dataset=True)
    model = RagTokenForGeneration.from_pretrained(model_name)
    model.to(device)

    ems = []
    f1s = []
    times = []

    for i, ex in enumerate(val_examples):
        if i % 50 == 0:
            print(f"  Processing {i+1}/{len(val_examples)}...")

        inputs = tokenizer(
            ex["question"],
            ex["context"],
            return_tensors="pt",
            truncation=True,
            max_length=384,
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        start_t = time.time()
        with torch.no_grad():
            generated = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                num_beams=2,
                max_length=50,
            )
        times.append(time.time() - start_t)

        pred = tokenizer.decode(generated[0], skip_special_tokens=True)
        ref = ex["answer_text"]

        pred_norm = " ".join(pred.lower().strip().split())
        ref_norm = " ".join(ref.lower().strip().split())
        ems.append(1.0 if pred_norm == ref_norm else 0.0)

        pred_tokens = set(pred_norm.split())
        ref_tokens = set(ref_norm.split())
        if not pred_tokens or not ref_tokens:
            f1s.append(1.0 if pred_tokens == ref_tokens else 0.0)
        else:
            common = pred_tokens & ref_tokens
            if not common:
                f1s.append(0.0)
            else:
                prec = len(common) / len(pred_tokens)
                rec = len(common) / len(ref_tokens)
                f1s.append(2 * prec * rec / (prec + rec))

    metrics = {
        "model": model_name,
        "exact_match": float(np.mean(ems)),
        "f1": float(np.mean(f1s)),
        "avg_inference_time_seconds": float(np.mean(times)),
        "total_val_samples": len(val_examples),
    }

    print(f"\nRAG Results for {model_name}:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    return metrics
