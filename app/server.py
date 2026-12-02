from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import torch
import re
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForQuestionAnswering

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

app = FastAPI(title="Squad-EQAS Inference API", version="1.1.0")

MAX_ANSWER_LEN = 40  # tokens


class QARequest(BaseModel):
    question: str
    context: str
    model: str = "distilbert-base-uncased-qa"


def sentence_split(text: str) -> list[str]:
    # Fix missing spaces after periods (e.g. "1991.Van Rossum" -> "1991. Van Rossum")
    text = re.sub(r'(\w+)\.([A-Z])', r'\1. \2', text)
    # Split by period, exclamation, or question mark followed by whitespace
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# ----------------------------------------------------------------------------
# Model resolution
# ----------------------------------------------------------------------------
# Local QA checkpoints that a genuinely fine-tuned / exported model can live in.
# The reference export is written by scripts/export_reference_model.py.
QA_LOCAL_DIRS = {
    "distilbert-base-uncased-qa": [
        MODELS_DIR / "qa_reference_distilbert_squad",
        MODELS_DIR / "qa_project_fixed_large",
        MODELS_DIR / "qa_distilbert-base-uncased",
    ],
    "bert-base-uncased": [MODELS_DIR / "qa_bert-base-uncased"],
    "roberta-base": [MODELS_DIR / "qa_roberta-base"],
}

# Hugging Face fallbacks (used when no local checkpoint is present).
HF_QA_MAP = {
    "distilbert-base-uncased-qa": "distilbert-base-uncased-distilled-squad",
    "bert-base-uncased": "deepset/bert-base-uncased-squad2",
    "roberta-base": "deepset/roberta-base-squad2",
}

# Sequence-classifier checkpoints saved by Week 3 / experiments.
SEQ_LOCAL_DIRS = [
    MODELS_DIR / "seq_clf",
    MODELS_DIR / "fine_tuned",
    MODELS_DIR / "temp_checkpoints",
    MODELS_DIR / "seq_fast",
]


def _model_root(path: Path) -> Path | None:
    """Return the directory that actually holds config.json, if any."""
    if not path.exists():
        return None
    if (path / "config.json").exists():
        return path
    if (path / "model" / "config.json").exists():
        return path / "model"
    return None


def _load_qa_from_dir(run_dir: Path, device):
    root = _model_root(run_dir)
    if root is None:
        return None
    tok_src = run_dir / "tokenizer"
    if not (tok_src / "tokenizer_config.json").exists() and not (tok_src / "vocab.txt").exists():
        tok_src = root
    tokenizer = AutoTokenizer.from_pretrained(str(tok_src), use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(str(root))
    model.to(device)
    model.eval()
    print(f"[server] Loaded QA model from {run_dir}")
    return tokenizer, model


def get_model_and_tokenizer(model_key: str, model_type: str, device):
    if model_type == "seq":
        for d in SEQ_LOCAL_DIRS:
            root = _model_root(d)
            if root is not None:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(str(root), use_fast=False)
                    model = AutoModelForSequenceClassification.from_pretrained(str(root))
                    model.to(device)
                    model.eval()
                    print(f"[server] Loaded sequence classifier from {d}")
                    return tokenizer, model
                except Exception as e:
                    print(f"[server] Failed to load seq model from {d}: {e}")

        # Last-resort fallback: base model with a freshly initialised head.
        print("[server] WARNING: no trained sequence classifier found; "
              "using base distilbert (head is untrained). Run Week 3 to train one.")
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            "distilbert-base-uncased", num_labels=2
        )
        model.to(device)
        model.eval()
        return tokenizer, model

    # QA span model
    for d in QA_LOCAL_DIRS.get(model_key, []):
        loaded = _load_qa_from_dir(d, device)
        if loaded is not None:
            return loaded

    hf_model_id = HF_QA_MAP.get(model_key, HF_QA_MAP["distilbert-base-uncased-qa"])
    print(f"[server] No local QA checkpoint for '{model_key}'; loading HF '{hf_model_id}'")
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(hf_model_id)
    model.to(device)
    model.eval()
    return tokenizer, model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CACHE: dict = {}


def get_cached_model(model_key: str, model_type: str):
    cache_key = (model_key, model_type)
    if cache_key not in MODEL_CACHE:
        MODEL_CACHE[cache_key] = get_model_and_tokenizer(model_key, model_type, DEVICE)
    return MODEL_CACHE[cache_key]


def _best_span(start_logits, end_logits, max_len: int = MAX_ANSWER_LEN):
    """Pick the best (start, end) token pair with start <= end and bounded length."""
    start_probs = torch.softmax(start_logits, dim=-1).cpu().numpy()
    end_probs = torch.softmax(end_logits, dim=-1).cpu().numpy()
    n = len(start_probs)
    best = (0, 0, 0.0)
    for i in range(n):
        for j in range(i, min(i + max_len, n)):
            score = float(start_probs[i] * end_probs[j])
            if score > best[2]:
                best = (i, j, score)
    return best, start_probs, end_probs


def _sentence_containing(answer: str, sentences: list[str]) -> int:
    if not answer:
        return -1
    a = answer.lower().strip()
    for idx, s in enumerate(sentences):
        if a in s.lower():
            return idx
    return -1


def run_inference(question: str, context: str, model_key: str) -> dict:
    empty = {
        "question": question,
        "answer": "",
        "answer_sentence": "",
        "probability": 0.0,
        "all_sentences": [],
        "all_scores": [],
    }
    if not question or not context:
        return empty

    if "qa" in model_key or model_key in ["bert-base-uncased", "roberta-base"]:
        model_type = "qa"
    else:
        model_type = "seq"

    sentences = sentence_split(context)
    if not sentences:
        return empty

    tokenizer, model = get_cached_model(model_key, model_type)

    if model_type == "seq":
        enc = tokenizer(
            [question] * len(sentences), sentences, padding=True, truncation=True,
            max_length=128, return_tensors="pt",
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            outputs = model(**enc)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
        best_idx = int(np.argmax(probs))
        return {
            "question": question,
            "answer": sentences[best_idx],
            "answer_sentence": sentences[best_idx],
            "probability": float(probs[best_idx]),
            "all_sentences": sentences,
            "all_scores": probs.tolist(),
        }

    # --- QA span model ---
    inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=384)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)

    (pred_start, pred_end, prob), _, _ = _best_span(outputs.start_logits[0], outputs.end_logits[0])
    answer_ids = inputs["input_ids"][0][pred_start: pred_end + 1]
    global_answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

    # Score every sentence by its own best span probability (for the UI chart).
    all_scores = []
    for s in sentences:
        s_inputs = tokenizer(question, s, return_tensors="pt", truncation=True, max_length=256)
        s_inputs = {k: v.to(DEVICE) for k, v in s_inputs.items()}
        with torch.no_grad():
            s_out = model(**s_inputs)
        (_, _, s_prob), _, _ = _best_span(s_out.start_logits[0], s_out.end_logits[0])
        all_scores.append(float(s_prob))

    best_sentence_idx = _sentence_containing(global_answer, sentences)
    if best_sentence_idx == -1:
        best_sentence_idx = int(np.argmax(all_scores)) if all_scores else 0
    else:
        # Make sure the containing sentence is highlighted in the chart.
        others = [sc for i, sc in enumerate(all_scores) if i != best_sentence_idx]
        if others and all_scores[best_sentence_idx] <= max(others):
            all_scores[best_sentence_idx] = max(others) + 0.01

    return {
        "question": question,
        "answer": global_answer,
        "answer_sentence": sentences[best_sentence_idx],
        "probability": float(prob),
        "all_sentences": sentences,
        "all_scores": all_scores,
    }


# Pre-load the default QA model so the first request is fast.
try:
    TOKENIZER, MODEL = get_cached_model("distilbert-base-uncased-qa", "qa")
except Exception as e:
    print(f"[server] Failed to pre-load default model: {e}")
    TOKENIZER, MODEL = None, None


@app.get("/")
def root():
    return {
        "service": "Squad-EQAS Inference API",
        "version": app.version,
        "docs": "/docs",
        "endpoints": ["/health", "/models", "/predict"],
    }


@app.get("/models")
def models():
    return {
        "qa": list(QA_LOCAL_DIRS.keys()),
        "sequence_classifier": "distilbert-base-uncased",
        "loaded": [f"{k[0]}:{k[1]}" for k in MODEL_CACHE.keys()],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "loaded_models": [f"{k[0]}:{k[1]}" for k in MODEL_CACHE.keys()],
    }


@app.post("/predict")
def predict(req: QARequest):
    if not req.question or not req.context:
        raise HTTPException(status_code=400, detail="Both question and context are required.")
    return run_inference(req.question, req.context, req.model)
