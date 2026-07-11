from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
)
from datasets import Dataset

from config import MODELS_DIR, RESULTS_DIR, GENERATIVE_MODELS
from data_utils import load_squad_raw, prepare_generative_examples

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_gen_dataset(examples: list[dict], tokenizer, model_name: str, max_input: int = 384, max_target: int = 64):
    prefix = ""
    if "t5" in model_name.lower():
        prefix = "question: "

    inputs = [prefix + ex["question"] + " context: " + ex["context"] for ex in examples]
    targets = [ex["answer_text"] for ex in examples]

    model_inputs = tokenizer(inputs, max_length=max_input, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=max_target, truncation=True, padding="max_length")

    model_inputs["labels"] = labels["input_ids"]
    model_inputs["labels"] = [
        [-100 if token == tokenizer.pad_token_id else token for token in label]
        for label in model_inputs["labels"]
    ]
    return model_inputs


def train_generative_qa(
    model_name: str,
    train_size: int = 3000,
    val_size: int = 500,
) -> dict[str, Any]:
    print(f"\n{'='*60}")
    print(f"Training Generative QA: {model_name}")
    print(f"{'='*60}")

    train_raw, val_raw = load_squad_raw()
    train_examples = prepare_generative_examples(train_raw, train_size)
    val_examples = prepare_generative_examples(val_raw, val_size)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.to(device)

    model_cfg = GENERATIVE_MODELS.get(model_name, {})
    max_input = model_cfg.get("max_length", 384)
    max_target = model_cfg.get("max_target_length", 64)

    train_enc = prepare_gen_dataset(train_examples, tokenizer, model_name, max_input, max_target)
    val_enc = prepare_gen_dataset(val_examples, tokenizer, model_name, max_input, max_target)

    train_dataset = Dataset.from_dict(train_enc)
    val_dataset = Dataset.from_dict(val_enc)

    run_dir = MODELS_DIR / f"gen_{model_name.replace('/', '_')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(run_dir),
        eval_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        weight_decay=0.01,
        predict_with_generate=True,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        seed=42,
        fp16=torch.cuda.is_available(),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=default_data_collator,
        tokenizer=tokenizer,
    )

    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time

    eval_results = trainer.predict(val_dataset)
    pred_texts = tokenizer.batch_decode(eval_results.predictions, skip_special_tokens=True)
    ref_texts = [ex["answer_text"] for ex in val_examples]

    ems = []
    f1s = []
    for pred, ref in zip(pred_texts, ref_texts):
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
        "train_time_seconds": round(train_time, 2),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
    }

    print(f"\nResults for {model_name}:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    model.save_pretrained(str(run_dir / "model"))
    tokenizer.save_pretrained(str(run_dir / "tokenizer"))

    samples_out = [{"pred": p, "ref": r} for p, r in zip(pred_texts[:20], ref_texts[:20])]
    (run_dir / "sample_predictions.json").write_text(json.dumps(samples_out, indent=2), encoding="utf-8")

    return metrics
