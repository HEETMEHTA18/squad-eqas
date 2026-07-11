from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

from config import MODELS_DIR, RESULTS_DIR, HPARAM_DEFAULT, HPARAM_GRID
from data_utils import (
    load_squad_raw,
    prepare_qa_span_examples,
    SQuADQADataset,
    tokenize_qa_span,
    compute_qa_metrics,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_qa_span(
    model_name: str,
    train_size: int = 5000,
    val_size: int = 1000,
    hparam_overrides: dict[str, Any] | None = None,
    output_tag: str = "",
) -> dict[str, Any]:
    hparams = dict(HPARAM_DEFAULT)
    if hparam_overrides:
        hparams.update(hparam_overrides)

    tag = output_tag or model_name.replace("/", "_")
    run_dir = MODELS_DIR / f"qa_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Training QA span model: {model_name}")
    print(f"Hyperparameters: {json.dumps({k: v for k, v in hparams.items() if isinstance(v, (int, float, str))}, indent=2)}")
    print(f"{'='*60}")

    train_raw, val_raw = load_squad_raw()
    train_examples = prepare_qa_span_examples(train_raw, train_size)
    val_examples = prepare_qa_span_examples(val_raw, val_size)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    train_enc = tokenize_qa_span(
        train_examples, tokenizer, max_length=hparams["max_seq_length"], doc_stride=hparams["doc_stride"]
    )
    val_enc = tokenize_qa_span(
        val_examples, tokenizer, max_length=hparams["max_seq_length"], doc_stride=hparams["doc_stride"]
    )

    train_dataset = SQuADQADataset(train_enc)
    val_dataset = SQuADQADataset(val_enc)

    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.to(device)

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        eval_strategy=hparams["eval_strategy"],
        learning_rate=hparams["learning_rate"],
        per_device_train_batch_size=hparams["per_device_train_batch_size"],
        per_device_eval_batch_size=hparams["per_device_eval_batch_size"],
        num_train_epochs=hparams["num_train_epochs"],
        weight_decay=hparams["weight_decay"],
        warmup_steps=hparams["warmup_steps"],
        max_grad_norm=hparams["max_grad_norm"],
        logging_steps=hparams["logging_steps"],
        save_strategy=hparams["save_strategy"],
        report_to=hparams["report_to"],
        seed=hparams["seed"],
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=default_data_collator,
    )

    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time

    eval_results = trainer.predict(val_dataset)
    start_logits = torch.tensor(eval_results.predictions[0])
    end_logits = torch.tensor(eval_results.predictions[1])
    start_pos = torch.tensor(val_enc["start_positions"])
    end_pos = torch.tensor(val_enc["end_positions"])

    metrics = compute_qa_metrics(start_logits, end_logits, start_pos, end_pos)
    metrics["train_time_seconds"] = round(train_time, 2)
    metrics["model"] = model_name
    metrics["hparams"] = {k: v for k, v in hparams.items() if isinstance(v, (int, float, str))}
    metrics["train_samples"] = len(train_dataset)
    metrics["val_samples"] = len(val_dataset)

    print(f"\nResults for {model_name}:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif not isinstance(v, dict):
            print(f"  {k}: {v}")

    model.save_pretrained(str(run_dir / "model"))
    tokenizer.save_pretrained(str(run_dir / "tokenizer"))

    return metrics


def hyperparameter_sweep(
    model_name: str,
    train_size: int = 2000,
    val_size: int = 500,
) -> list[dict[str, Any]]:
    results = []
    keys = list(HPARAM_GRID.keys())
    from itertools import product
    for values in product(*HPARAM_GRID.values()):
        overrides = dict(zip(keys, values))
        print(f"\n>>> Sweep: {model_name} | {overrides}")
        try:
            metrics = train_qa_span(
                model_name,
                train_size=train_size,
                val_size=val_size,
                hparam_overrides=overrides,
                output_tag=f"{model_name.replace('/', '_')}_sweep",
            )
            results.append(metrics)
        except Exception as e:
            print(f"  Sweep failed for {overrides}: {e}")
    df = pd.DataFrame(results)
    sweep_path = RESULTS_DIR / f"sweep_{model_name.replace('/', '_')}.csv"
    df.to_csv(sweep_path, index=False)
    print(f"\nSweep results saved to {sweep_path}")
    return results


def kfold_train_qa_span(
    model_name: str,
    total_samples: int = 6000,
    k: int = 5,
    hparam_overrides: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    train_raw, _ = load_squad_raw()
    all_examples = prepare_qa_span_examples(train_raw, total_samples)
    random.shuffle(all_examples)

    fold_size = len(all_examples) // k
    all_metrics = []

    for fold in range(k):
        print(f"\n{'='*40}")
        print(f"K-Fold {fold+1}/{k}")
        print(f"{'='*40}")

        val_fold = all_examples[fold * fold_size : (fold + 1) * fold_size]
        train_fold = all_examples[: fold * fold_size] + all_examples[(fold + 1) * fold_size :]

        hparams = dict(HPARAM_DEFAULT)
        if hparam_overrides:
            hparams.update(hparam_overrides)

        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        train_enc = tokenize_qa_span(train_fold, tokenizer, max_length=hparams["max_seq_length"], doc_stride=hparams["doc_stride"])
        val_enc = tokenize_qa_span(val_fold, tokenizer, max_length=hparams["max_seq_length"], doc_stride=hparams["doc_stride"])

        train_dataset = SQuADQADataset(train_enc)
        val_dataset = SQuADQADataset(val_enc)

        model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        model.to(device)

        run_dir = MODELS_DIR / f"qa_{model_name.replace('/', '_')}_fold{fold}"
        training_args = TrainingArguments(
            output_dir=str(run_dir),
            eval_strategy="epoch",
            learning_rate=hparams["learning_rate"],
            per_device_train_batch_size=hparams["per_device_train_batch_size"],
            per_device_eval_batch_size=hparams["per_device_eval_batch_size"],
            num_train_epochs=hparams["num_train_epochs"],
            weight_decay=hparams["weight_decay"],
        warmup_steps=hparams["warmup_steps"],
            logging_steps=50,
            save_strategy="no",
            report_to="none",
            seed=42 + fold,
            fp16=torch.cuda.is_available(),
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=default_data_collator,
        )

        start_t = time.time()
        trainer.train()
        train_t = time.time() - start_t

        eval_out = trainer.predict(val_dataset)
        start_logits = torch.tensor(eval_out.predictions[0])
        end_logits = torch.tensor(eval_out.predictions[1])
        start_pos = torch.tensor(val_enc["start_positions"])
        end_pos = torch.tensor(val_enc["end_positions"])

        metrics = compute_qa_metrics(start_logits, end_logits, start_pos, end_pos)
        metrics["train_time_seconds"] = round(train_t, 2)
        metrics["model"] = model_name
        metrics["fold"] = fold
        metrics["train_samples"] = len(train_dataset)
        metrics["val_samples"] = len(val_dataset)
        all_metrics.append(metrics)

        print(f"Fold {fold+1} EM: {metrics['exact_match']:.4f}")

    df = pd.DataFrame(all_metrics)
    df.to_csv(RESULTS_DIR / f"kfold_{model_name.replace('/', '_')}.csv", index=False)

    summary = {
        "model": model_name,
        "k": k,
        "mean_em": df["exact_match"].mean(),
        "std_em": df["exact_match"].std(),
        "mean_start_acc": df["start_accuracy"].mean(),
        "mean_end_acc": df["end_accuracy"].mean(),
        "mean_train_time": df["train_time_seconds"].mean(),
    }
    print(f"\nK-Fold Summary for {model_name}:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    (RESULTS_DIR / f"kfold_summary_{model_name.replace('/', '_')}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    return all_metrics
