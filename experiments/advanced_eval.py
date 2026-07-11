from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

from config import RESULTS_DIR
from data_utils import load_squad_raw, prepare_qa_span_examples, normalize_answer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def f1_score(pred: str, ref: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    ref_tokens = normalize_answer(ref).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, ref: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(ref))


def classify_question_type(question: str) -> str:
    q = question.lower().strip()
    if q.startswith("what"):
        return "what"
    if q.startswith("who"):
        return "who"
    if q.startswith("where"):
        return "where"
    if q.startswith("when"):
        return "when"
    if q.startswith("why"):
        return "why"
    if q.startswith("how"):
        return "how"
    if q.startswith("which"):
        return "which"
    return "other"


def advanced_evaluation(
    model_name: str = "distilbert-base-uncased",
    val_size: int = 1000,
) -> dict[str, Any]:
    print(f"\n{'='*60}")
    print(f"Advanced Evaluation: {model_name}")
    print(f"{'='*60}")

    _, val_raw = load_squad_raw()
    val_examples = prepare_qa_span_examples(val_raw, val_size)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.to(device)
    model.eval()

    results_by_type: dict[str, list[dict]] = {}
    results_by_length: dict[str, list[dict]] = {}

    for ex in val_examples:
        q_type = classify_question_type(ex["question"])
        if q_type not in results_by_type:
            results_by_type[q_type] = []

        ctx_len = len(ex["context"].split())
        if ctx_len < 50:
            len_bucket = "short (<50)"
        elif ctx_len < 150:
            len_bucket = "medium (50-150)"
        else:
            len_bucket = "long (>150)"
        if len_bucket not in results_by_length:
            results_by_length[len_bucket] = []

        inputs = tokenizer(
            ex["question"],
            ex["context"],
            return_tensors="pt",
            truncation=True,
            max_length=384,
            padding=True,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        pred_start = outputs.start_logits.argmax(dim=-1).item()
        pred_end = outputs.end_logits.argmax(dim=-1).item()

        input_ids = inputs["input_ids"][0]
        pred_tokens = input_ids[pred_start : pred_end + 1]
        pred_answer = tokenizer.decode(pred_tokens, skip_special_tokens=True)

        gold_answer = ex["answer_text"]
        em = exact_match(pred_answer, gold_answer)
        f1 = f1_score(pred_answer, gold_answer)

        result = {"em": em, "f1": f1, "question": ex["question"], "pred": pred_answer, "gold": gold_answer}

        results_by_type[q_type].append(result)
        results_by_length[len_bucket].append(result)

    # Aggregate results
    report = {
        "model": model_name,
        "overall": {},
        "by_question_type": {},
        "by_context_length": {},
        "total_samples": val_size,
    }

    all_ems = [ex["em"] for ex_list in results_by_type.values() for ex in ex_list]
    all_f1s = [ex["f1"] for ex_list in results_by_type.values() for ex in ex_list]
    report["overall"] = {
        "exact_match": float(np.mean(all_ems)),
        "f1": float(np.mean(all_f1s)),
        "total": len(all_ems),
    }
    print(f"\nOverall: EM={report['overall']['exact_match']:.4f}, F1={report['overall']['f1']:.4f}")

    print("\nBy Question Type:")
    for q_type, items in sorted(results_by_type.items()):
        em = float(np.mean([i["em"] for i in items]))
        f1_val = float(np.mean([i["f1"] for i in items]))
        report["by_question_type"][q_type] = {"exact_match": round(em, 4), "f1": round(f1_val, 4), "count": len(items)}
        print(f"  {q_type:8s} | EM={em:.4f} | F1={f1_val:.4f} | count={len(items)}")

    print("\nBy Context Length:")
    for bucket, items in sorted(results_by_length.items()):
        em = float(np.mean([i["em"] for i in items]))
        f1_val = float(np.mean([i["f1"] for i in items]))
        report["by_context_length"][bucket] = {"exact_match": round(em, 4), "f1": round(f1_val, 4), "count": len(items)}
        print(f"  {bucket:20s} | EM={em:.4f} | F1={f1_val:.4f} | count={len(items)}")

    # BERTScore (sample-based)
    try:
        from bert_score import score as bert_score_fn
        print("\nComputing BERTScore (on sample of 100)...")
        sample_items = val_examples[:100]
        preds = []
        refs = []
        for ex in sample_items:
            inputs = tokenizer(ex["question"], ex["context"], return_tensors="pt", truncation=True, max_length=384).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            ps, pe = outputs.start_logits.argmax(dim=-1).item(), outputs.end_logits.argmax(dim=-1).item()
            preds.append(tokenizer.decode(inputs["input_ids"][0][ps:pe+1], skip_special_tokens=True))
            refs.append(ex["answer_text"])
        P, R, F1 = bert_score_fn(preds, refs, lang="en", verbose=False)
        report["bertscore"] = {
            "precision": float(P.mean()),
            "recall": float(R.mean()),
            "f1": float(F1.mean()),
        }
        print(f"  BERTScore F1: {float(F1.mean()):.4f}")
    except ImportError:
        print("  BERTScore not installed, skipping")
    except Exception as e:
        print(f"  BERTScore error: {e}, skipping")

    (RESULTS_DIR / "advanced_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nAdvanced evaluation saved to results/advanced_evaluation.json")

    return report
