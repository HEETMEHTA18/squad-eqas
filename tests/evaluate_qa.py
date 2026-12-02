"""
Reproducible evaluation harness for Squad-EQAS.

It answers three questions:
  1. Does the project's own fine-tuned checkpoint actually extract answers?
  2. Does the local evaluation metric (EM / F1) behave correctly?
  3. Which question types / inputs does the system handle?

Usage:
    python tests/evaluate_qa.py                       # local checkpoint, 200 samples
    python tests/evaluate_qa.py --n-samples 50        # faster
    python tests/evaluate_qa.py --reference           # also score the HF reference model
    python tests/evaluate_qa.py --model-dir models/qa_distilbert-base-uncased

Notes:
  * Uses the project's own normalization/EM/F1 logic (independent re-implementation
    of data_utils.normalize_answer + advanced_eval.f1_score).
  * `--reference` downloads/uses distilbert-base-uncased-distilled-squad, a genuinely
    SQuAD-fine-tuned model, to prove the harness is sound.
"""
from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dataset_analysis.csv"


# ----------------------------- metrics --------------------------------------
def normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    p, r = common / len(pt), common / len(gt)
    return 2 * p * r / (p + r)


# ----------------------------- inference ------------------------------------
def load(model_dir: Path):
    # The project stores weights under <run>/model/ and tokenizer under <run>/tokenizer/,
    # but also support a flat directory that points straight at the weights.
    weights_dir = model_dir / "model" if (model_dir / "model" / "config.json").exists() else model_dir
    tok_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").exists() else weights_dir
    tok = AutoTokenizer.from_pretrained(str(tok_dir), use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(str(weights_dir))
    model.eval()
    return tok, model


@torch.no_grad()
def answer(tok, model, question: str, context: str, max_length: int = 384):
    enc = tok(question, context, return_tensors="pt", truncation=True, max_length=max_length)
    out = model(**enc)
    s = int(out.start_logits.argmax())
    e = int(out.end_logits.argmax())
    if e < s:
        s, e = e, s
    pred = tok.decode(enc["input_ids"][0][s : e + 1], skip_special_tokens=True).strip()
    conf = float(
        torch.softmax(out.start_logits, -1)[0, s] * torch.softmax(out.end_logits, -1)[0, e]
    )
    return pred, conf


# ----------------------------- test battery ---------------------------------
BATTERY = [
    ("factoid (who)", "Who won Super Bowl 50?",
     "Super Bowl 50 was played in 2016. The Denver Broncos defeated the Carolina Panthers 24-10.",
     "Denver Broncos"),
    ("multi-sentence", "Where was the 2016 game played?",
     "Super Bowl 50 was an American football game. Denver beat Carolina. The game was played at Levi's Stadium in Santa Clara, California.",
     "Levi's Stadium"),
    ("date (when)", "When was the Eiffel Tower completed?",
     "The Eiffel Tower was completed in 1889. It was designed by Gustave Eiffel.", "1889"),
    ("numeric (how many)", "How many players are on a soccer team?",
     "A soccer team has eleven players on the field at a time.", "eleven"),
    ("location (where)", "Where is the Louvre located?",
     "The Louvre is the world's largest art museum and is located in Paris, France.", "Paris"),
    ("paraphrase", "Who penned the play Hamlet?",
     "Hamlet is a tragedy written by William Shakespeare between 1599 and 1601.", "William Shakespeare"),
    ("answer at start", "What is the capital of France?",
     "Paris is the capital and largest city of France.", "Paris"),
    ("multi-word span", "What is the name of the river in Paris?",
     "Paris is the capital of France and is situated on the Seine River.", "Seine River"),
    ("long context", "What color were the Broncos' jerseys?",
     "Super Bowl 50 was played between the Denver Broncos and Carolina Panthers. " * 8
     + "The Broncos elected to wear their road white jerseys.", "white"),
    ("unanswerable", "Who is the CEO of OpenAI?",
     "Paris is the capital of France. The Eiffel Tower is in Paris.", None),
]


def run_battery(tok, model) -> None:
    print("\n=== Hand-crafted test battery ===")
    print(f"{'type':18} {'pass':5} {'conf':>6}  {'prediction':40} {'gold'}")
    print("-" * 100)
    passed = 0
    scored = 0
    for name, q, c, gold in BATTERY:
        pred, conf = answer(tok, model, q, c)
        if gold is None:  # unanswerable: we only flag empty output
            ok = "n/a"
        else:
            scored += 1
            ok = "yes" if gold.lower() in pred.lower() and pred else "NO"
            passed += ok == "yes"
        print(f"{name:18} {ok:5} {conf:6.3f}  {repr(pred)[:40]:40} {gold or '(none)'}")
    if scored:
        print(f"\nBattery pass rate: {passed}/{scored} = {passed / scored:.1%}")


def run_squad(tok, model, n: int) -> dict:
    df = pd.read_csv(DATA)
    val = df[df["split"] == "validation"].sample(min(n, (df["split"] == "validation").sum()), random_state=42)
    ems, f1s, in_question = [], [], 0
    for _, r in val.iterrows():
        q, c, g = str(r["question"]), str(r["context"]), str(r["answer_text"])
        pred, _ = answer(tok, model, q, c)
        ems.append(exact_match(pred, g))
        f1s.append(f1_score(pred, g))
        n_q = len(tok(q, add_special_tokens=False)["input_ids"])
        enc = tok(q, c, truncation=True, max_length=384)
        # recompute span to know where it landed
        e = int(model(**{k: torch.tensor([v]) for k, v in enc.items()}).end_logits.argmax())
        if e < n_q:
            in_question += 1
    return {
        "n": len(val),
        "em": float(np.mean(ems)),
        "f1": float(np.mean(f1s)),
        "landed_in_question": in_question,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/qa_distilbert-base-uncased")
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--reference", action="store_true",
                    help="also evaluate distilbert-base-uncased-distilled-squad")
    ap.add_argument("--skip-battery", action="store_true")
    args = ap.parse_args()

    model_dir = ROOT / args.model_dir
    print(f"Loading project checkpoint: {model_dir}")
    tok, model = load(model_dir)

    if not args.skip_battery:
        run_battery(tok, model)

    print(f"\n=== SQuAD validation sample (n={args.n_samples}) — project checkpoint ===")
    r = run_squad(tok, model, args.n_samples)
    print(f"  EM = {r['em']:.4f} | F1 = {r['f1']:.4f} | "
          f"prediction inside question segment = {r['landed_in_question']}/{r['n']}")

    if args.reference:
        name = "distilbert-base-uncased-distilled-squad"
        print(f"\n=== Same sample — reference model ({name}) ===")
        rtok = AutoTokenizer.from_pretrained(name)
        rmodel = AutoModelForQuestionAnswering.from_pretrained(name).eval()
        rr = run_squad(rtok, rmodel, args.n_samples)
        print(f"  EM = {rr['em']:.4f} | F1 = {rr['f1']:.4f}")


if __name__ == "__main__":
    main()
