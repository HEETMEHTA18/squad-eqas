from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

app = FastAPI(title="Squad-EQAS Inference API")


class QARequest(BaseModel):
    question: str
    context: str


def load_model_tokenizer(path: Path | str):
    path = Path(path)
    if path.exists():
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=False)
            model = AutoModelForSequenceClassification.from_pretrained(str(path))
            model.eval()
            return tokenizer, model
        except Exception as e:
            print(f"Failed to load checkpoint from {path}: {e}. Falling back to baseline model.")
            
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.eval()
    return tokenizer, model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = ROOT / "models" / "fine_tuned"
if not MODEL_PATH.exists():
    MODEL_PATH = ROOT / "models" / "temp_checkpoints"

TOKENIZER, MODEL = load_model_tokenizer(MODEL_PATH)
MODEL.to(DEVICE)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


@app.post("/predict")
def predict(req: QARequest):
    if not req.question or not req.context:
        raise HTTPException(status_code=400, detail="Both question and context are required.")

    sentences = [s.strip() for s in req.context.split('.') if s.strip()]
    if not sentences:
        return {"question": req.question, "answer_sentence": "", "probability": 0.0}

    enc = TOKENIZER([req.question] * len(sentences), sentences, padding=True, truncation=True, max_length=128, return_tensors="pt")
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        outputs = MODEL(**enc)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    best_idx = int(np.argmax(probs))
    return {
        "question": req.question,
        "answer_sentence": sentences[best_idx],
        "probability": float(probs[best_idx]),
        "all_sentences": sentences,
        "all_scores": probs.tolist(),
    }
