from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import torch
import re
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForQuestionAnswering

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

app = FastAPI(title="Squad-EQAS Inference API")


class QARequest(BaseModel):
    question: str
    context: str
    model: str = "distilbert-base-uncased"


def sentence_split(text: str) -> list[str]:
    # Fix missing spaces after periods (e.g. "1991.Van Rossum" -> "1991. Van Rossum")
    text = re.sub(r'(\w+)\.([A-Z])', r'\1. \2', text)
    # Split by period, exclamation, or question mark followed by whitespace
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def get_model_and_tokenizer(model_key: str, model_type: str):
    if model_type == "seq":
        # Check local path
        local_path = ROOT / "models" / "fine_tuned"
        if not local_path.exists():
            local_path = ROOT / "models" / "temp_checkpoints"
            
        if local_path.exists() and (local_path / "config.json").exists():
            try:
                tokenizer = AutoTokenizer.from_pretrained(str(local_path), use_fast=False)
                model = AutoModelForSequenceClassification.from_pretrained(str(local_path))
                model.eval()
                return tokenizer, model
            except Exception as e:
                print(f"Failed to load local sequence classifier from {local_path}: {e}")
                
        # Fallback to HF base sequence classifier
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
        model.eval()
        return tokenizer, model

    elif model_type == "qa":
        # Check local path first
        tag = model_key.replace("/", "_")
        local_path = ROOT / "models" / f"qa_{tag}" / "model"
        local_tok_path = ROOT / "models" / f"qa_{tag}" / "tokenizer"
        
        if local_path.exists() and (local_path / "config.json").exists():
            try:
                tok_dir = local_tok_path if local_tok_path.exists() else local_path
                tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), use_fast=True)
                model = AutoModelForQuestionAnswering.from_pretrained(str(local_path))
                model.eval()
                return tokenizer, model
            except Exception as e:
                print(f"Failed to load local QA model from {local_path}: {e}")
                
        # Fallback to HF pre-trained QA models
        hf_mapping = {
            "distilbert-base-uncased-qa": "distilbert-base-uncased-distilled-squad",
            "bert-base-uncased": "deepset/bert-base-uncased-squad2",
            "roberta-base": "deepset/roberta-base-squad2",
        }
        hf_model_id = hf_mapping.get(model_key, "distilbert-base-uncased-distilled-squad")
        
        tokenizer = AutoTokenizer.from_pretrained(hf_model_id, use_fast=True)
        model = AutoModelForQuestionAnswering.from_pretrained(hf_model_id)
        model.eval()
        return tokenizer, model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CACHE = {}


def get_cached_model(model_key: str, model_type: str):
    cache_key = (model_key, model_type)
    if cache_key not in MODEL_CACHE:
        tokenizer, model = get_model_and_tokenizer(model_key, model_type)
        model.to(DEVICE)
        MODEL_CACHE[cache_key] = (tokenizer, model)
    return MODEL_CACHE[cache_key]


# Pre-load default model and expose TOKENIZER / MODEL for backwards compatibility
try:
    TOKENIZER, MODEL = get_cached_model("distilbert-base-uncased", "seq")
except Exception as e:
    print(f"Failed to pre-load default model: {e}")
    TOKENIZER, MODEL = None, None


def run_inference(question: str, context: str, model_key: str) -> dict:
    if not question or not context:
        return {"question": question, "answer_sentence": "", "probability": 0.0, "all_sentences": [], "all_scores": []}

    if "qa" in model_key or model_key in ["bert-base-uncased", "roberta-base"]:
        model_type = "qa"
    else:
        model_type = "seq"

    sentences = sentence_split(context)
    if not sentences:
        return {"question": question, "answer_sentence": "", "probability": 0.0, "all_sentences": [], "all_scores": []}

    tokenizer, model = get_cached_model(model_key, model_type)

    if model_type == "seq":
        enc = tokenizer([question] * len(sentences), sentences, padding=True, truncation=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            outputs = model(**enc)
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        best_idx = int(np.argmax(probs))
        return {
            "question": question,
            "answer_sentence": sentences[best_idx],
            "probability": float(probs[best_idx]),
            "all_sentences": sentences,
            "all_scores": probs.tolist(),
        }
    else:
        inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=384)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        
        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]
        
        start_probs = torch.softmax(start_logits, dim=-1).cpu().numpy()
        end_probs = torch.softmax(end_logits, dim=-1).cpu().numpy()
        
        pred_start = start_logits.argmax().item()
        pred_end = end_logits.argmax().item()
        
        global_answer = tokenizer.decode(inputs["input_ids"][0][pred_start : pred_end + 1], skip_special_tokens=True).strip()
        global_prob = float(start_probs[pred_start] * end_probs[pred_end])

        all_scores = []
        for s in sentences:
            s_inputs = tokenizer(question, s, return_tensors="pt", truncation=True, max_length=256)
            s_inputs = {k: v.to(DEVICE) for k, v in s_inputs.items()}
            with torch.no_grad():
                s_outputs = model(**s_inputs)
            s_start_probs = torch.softmax(s_outputs.start_logits[0], dim=-1).cpu().numpy()
            s_end_probs = torch.softmax(s_outputs.end_logits[0], dim=-1).cpu().numpy()
            
            best_s_prob = 0.0
            n_tokens = len(s_start_probs)
            for i in range(n_tokens):
                for j in range(i, n_tokens):
                    if i == 0 or j == 0:
                        continue
                    p = s_start_probs[i] * s_end_probs[j]
                    if p > best_s_prob:
                        best_s_prob = p
            all_scores.append(float(best_s_prob))
            
        best_sentence_idx = -1
        if global_answer:
            for idx, s in enumerate(sentences):
                if global_answer.lower() in s.lower():
                    best_sentence_idx = idx
                    break
        
        if best_sentence_idx != -1:
            max_other_score = max([sc for i, sc in enumerate(all_scores) if i != best_sentence_idx], default=0.0)
            if all_scores[best_sentence_idx] <= max_other_score:
                all_scores[best_sentence_idx] = max_other_score + 0.1
                
        return {
            "question": question,
            "answer_sentence": global_answer,
            "probability": global_prob,
            "all_sentences": sentences,
            "all_scores": all_scores,
        }


@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


@app.post("/predict")
def predict(req: QARequest):
    if not req.question or not req.context:
        raise HTTPException(status_code=400, detail="Both question and context are required.")
    return run_inference(req.question, req.context, req.model)
