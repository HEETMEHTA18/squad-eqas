from __future__ import annotations

import json
import os
import re
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from config import DATA_DIR, SPLIT_PATTERN

random.seed(42)


def safe_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def sentence_split(text: str) -> list[str]:
    parts = re.split(SPLIT_PATTERN, text.strip())
    return [p.strip() for p in parts if p.strip()]


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def load_squad_from_csv(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or DATA_DIR / "dataset_analysis.csv"
    df = pd.read_csv(path)
    str_cols = ["question", "context", "answer_text"]
    for c in str_cols:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    return df


def load_squad_raw() -> tuple[list[dict], list[dict]]:
    df = load_squad_from_csv()
    train_records = df[df["split"] == "train"].to_dict(orient="records")
    val_records = df[df["split"] == "validation"].to_dict(orient="records")
    return train_records, val_records


def prepare_qa_span_examples(
    records: list[dict], sample_size: int | None = None
) -> list[dict]:
    if sample_size and sample_size < len(records):
        records = random.sample(records, sample_size)
    out = []
    for item in records:
        question = item.get("question") or ""
        context = item.get("context") or ""
        answer_text = item.get("answer_text") or ""
        answer_start = item.get("answer_start")
        try:
            answer_start = int(answer_start)
        except (TypeError, ValueError):
            continue
        if not question.strip() or not context.strip() or not answer_text.strip():
            continue
        out.append({
            "id": item.get("id"),
            "title": item.get("title"),
            "question": question,
            "context": context,
            "answer_text": answer_text,
            "answer_start": answer_start,
        })
    return out


def prepare_generative_examples(
    records: list[dict], sample_size: int | None = None
) -> list[dict]:
    if sample_size and sample_size < len(records):
        records = random.sample(records, sample_size)
    out = []
    for item in records:
        question = item.get("question") or ""
        context = item.get("context") or ""
        answer_text = item.get("answer_text") or ""
        if not question.strip() or not context.strip() or not answer_text.strip():
            continue
        out.append({
            "question": question,
            "context": context,
            "answer_text": answer_text,
        })
    return out


class SQuADQADataset(torch.utils.data.Dataset):
    def __init__(self, encodings: dict[str, Any]):
        self.encodings = encodings

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])


def tokenize_qa_span(
    examples: list[dict],
    tokenizer: AutoTokenizer,
    max_length: int = 384,
    doc_stride: int = 128,
) -> dict[str, list]:
    questions = [ex["question"] for ex in examples]
    contexts = [ex["context"] for ex in examples]
    answer_starts = [ex["answer_start"] for ex in examples]
    answer_texts = [ex["answer_text"] for ex in examples]

    encodings = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    start_positions = []
    end_positions = []

    for i, offsets in enumerate(encodings["offset_mapping"]):
        sample_idx = encodings["overflow_to_sample_mapping"][i]
        ans_start = answer_starts[sample_idx]
        ans_text = answer_texts[sample_idx]
        ans_end = ans_start + len(ans_text) - 1

        sequence_ids = encodings.sequence_ids(i)
        context_start_idx = None
        for j, sid in enumerate(sequence_ids):
            if sid == 1:
                context_start_idx = j
                break
        if context_start_idx is None:
            start_positions.append(0)
            end_positions.append(0)
            continue

        tok_start = None
        tok_end = None
        for j, (offset, sid) in enumerate(zip(offsets, sequence_ids)):
            if sid != 1:
                continue
            # IMPORTANT: use the ABSOLUTE token index `j`, not a context-relative
            # offset. The model predicts positions over the full
            # [CLS] question [SEP] context [SEP] sequence, so labels must be
            # absolute. (A previous version used `j - context_start_idx`, which
            # pointed the model at question tokens.)
            if tok_start is None and offset[0] <= ans_start < offset[1]:
                tok_start = j
            if offset[0] < ans_end + 1 <= offset[1]:
                tok_end = j
                break

        if tok_start is not None and tok_end is not None and tok_end >= tok_start:
            start_positions.append(tok_start)
            end_positions.append(tok_end)
        else:
            start_positions.append(0)
            end_positions.append(0)

    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "start_positions": start_positions,
        "end_positions": end_positions,
    }


def compute_qa_metrics(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    start_positions: torch.Tensor,
    end_positions: torch.Tensor,
) -> dict[str, float]:
    pred_starts = start_logits.argmax(dim=-1)
    pred_ends = end_logits.argmax(dim=-1)
    exact_match = ((pred_starts == start_positions) & (pred_ends == end_positions)).float().mean().item()
    start_acc = (pred_starts == start_positions).float().mean().item()
    end_acc = (pred_ends == end_positions).float().mean().item()
    return {"exact_match": exact_match, "start_accuracy": start_acc, "end_accuracy": end_acc}
