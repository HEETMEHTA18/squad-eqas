"""Export the known-good SQuAD DistilBERT model into models/ for offline serving.

The project's own QA-span checkpoint was trained with a label-mapping bug (see
experiments/data_utils.py), so it cannot answer questions. Until a corrected
fine-tune finishes, the API serves this reference model. Re-run this script
whenever you need the local offline copy rebuilt.

Usage:
    python scripts/export_reference_model.py
"""
from pathlib import Path

from transformers import AutoModelForQuestionAnswering, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "qa_reference_distilbert_squad"
HF_ID = "distilbert-base-uncased-distilled-squad"


def main() -> None:
    (OUT / "model").mkdir(parents=True, exist_ok=True)
    (OUT / "tokenizer").mkdir(parents=True, exist_ok=True)

    print(f"Downloading/loading {HF_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(HF_ID, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(HF_ID)

    tokenizer.save_pretrained(str(OUT / "tokenizer"))
    model.save_pretrained(str(OUT / "model"))
    print(f"Exported reference QA model to {OUT}")
    print("API will now load it offline for model key 'distilbert-base-uncased-qa'.")


if __name__ == "__main__":
    main()
