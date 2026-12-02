"""Train the project's own extractive QA span model with corrected labels.

`experiments/data_utils.py::tokenize_qa_span` used to store context-relative
token indices, which taught the model to point inside the *question* instead of
the context. That bug is fixed; this script gives the corrected trainer a
first-class CLI so the project can produce its own working checkpoint.

Examples
--------
    # fast sanity run (~1-2 min on GPU)
    .venv/bin/python scripts/train_qa_fixed.py --train-size 500 --val-size 200 --epochs 1

    # a more useful checkpoint (~10-20 min on GPU)
    .venv/bin/python scripts/train_qa_fixed.py --train-size 5000 --val-size 1000 --epochs 2

The model is saved under `models/qa_<output-tag>/` with `model/` and
`tokenizer/` subdirectories, matching the layout the API expects.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from qa_span_trainer import train_qa_span  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune a corrected SQuAD span-QA model.")
    ap.add_argument("--model", default="distilbert-base-uncased",
                    help="Base checkpoint to fine-tune (default: distilbert-base-uncased).")
    ap.add_argument("--train-size", type=int, default=2000)
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-seq-length", type=int, default=384)
    ap.add_argument("--output-tag", default="project_fixed")
    args = ap.parse_args()

    metrics = train_qa_span(
        model_name=args.model,
        train_size=args.train_size,
        val_size=args.val_size,
        hparam_overrides={
            "num_train_epochs": args.epochs,
            "per_device_train_batch_size": args.batch_size,
            "learning_rate": args.lr,
            "max_seq_length": args.max_seq_length,
        },
        output_tag=args.output_tag,
    )

    out = ROOT / "results" / f"qa_training_{args.output_tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nMetrics written to {out}")
    print(f"Checkpoint: {ROOT / 'models' / ('qa_' + args.output_tag)}")
    print("\nEvaluate it with:")
    print(f"  .venv/bin/python tests/evaluate_qa.py --model-dir models/qa_{args.output_tag} --n-samples 200")


if __name__ == "__main__":
    main()
