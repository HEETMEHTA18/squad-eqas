from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "report"

SPLIT_PATTERN = r"(?<=[.!?])\s+"

MODEL_ZOO: dict[str, dict[str, Any]] = {
    "distilbert-base-uncased": {
        "type": "encoder",
        "params": 67_000_000,
        "family": "distilbert",
        "max_length": 384,
        "description": "Lightweight distilled BERT",
    },
    "bert-base-uncased": {
        "type": "encoder",
        "params": 110_000_000,
        "family": "bert",
        "max_length": 384,
        "description": "BERT base",
    },
    "bert-large-uncased": {
        "type": "encoder",
        "params": 340_000_000,
        "family": "bert",
        "max_length": 384,
        "description": "BERT large (slow)",
    },
    "roberta-base": {
        "type": "encoder",
        "params": 125_000_000,
        "family": "roberta",
        "max_length": 384,
        "description": "RoBERTa base",
    },
    "roberta-large": {
        "type": "encoder",
        "params": 355_000_000,
        "family": "roberta",
        "max_length": 384,
        "description": "RoBERTa large (very slow)",
    },
    "albert-base-v2": {
        "type": "encoder",
        "params": 12_000_000,
        "family": "albert",
        "max_length": 384,
        "description": "ALBERT base (parameter-efficient)",
    },
    "albert-xxlarge-v2": {
        "type": "encoder",
        "params": 235_000_000,
        "family": "albert",
        "max_length": 384,
        "description": "ALBERT xxlarge",
    },
    "google/electra-base-discriminator": {
        "type": "encoder",
        "params": 110_000_000,
        "family": "electra",
        "max_length": 384,
        "description": "ELECTRA base discriminator",
    },
    "microsoft/deberta-v3-base": {
        "type": "encoder",
        "params": 86_000_000,
        "family": "deberta",
        "max_length": 384,
        "description": "DeBERTaV3 base",
    },
    "xlnet-base-cased": {
        "type": "encoder",
        "params": 110_000_000,
        "family": "xlnet",
        "max_length": 384,
        "description": "XLNet base (autoregressive)",
    },
}

GENERATIVE_MODELS: dict[str, dict[str, Any]] = {
    "t5-small": {
        "type": "seq2seq",
        "params": 60_000_000,
        "max_length": 384,
        "max_target_length": 64,
        "description": "T5 small (generative QA)",
    },
    "t5-base": {
        "type": "seq2seq",
        "params": 220_000_000,
        "max_length": 384,
        "max_target_length": 64,
        "description": "T5 base",
    },
    "facebook/bart-base": {
        "type": "seq2seq",
        "params": 139_000_000,
        "max_length": 384,
        "max_target_length": 64,
        "description": "BART base (generative QA)",
    },
    "google/pegasus-xsum": {
        "type": "seq2seq",
        "params": 568_000_000,
        "max_length": 384,
        "max_target_length": 64,
        "description": "Pegasus (abstractive QA)",
    },
}

RAG_MODELS: dict[str, dict[str, Any]] = {
    "facebook/rag-token-base": {
        "type": "rag",
        "params": 626_000_000,
        "max_length": 384,
        "description": "RAG token base",
    },
}

HPARAM_GRID: dict[str, list[Any]] = {
    "learning_rate": [1e-5, 2e-5, 3e-5, 5e-5],
    "per_device_train_batch_size": [8, 16],
    "num_train_epochs": [2, 3],
}

HPARAM_DEFAULT: dict[str, Any] = {
    "learning_rate": 3e-5,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 32,
    "num_train_epochs": 3,
    "weight_decay": 0.01,
    "warmup_steps": 100,
    "max_grad_norm": 1.0,
    "logging_steps": 50,
    "eval_strategy": "epoch",
    "save_strategy": "no",
    "report_to": "none",
    "seed": 42,
    "max_seq_length": 384,
    "doc_stride": 128,
}
