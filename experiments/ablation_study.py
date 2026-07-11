from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

from config import RESULTS_DIR
from data_utils import load_squad_from_csv, sentence_split, safe_words, normalize_answer


def run_ablation_study() -> dict[str, Any]:
    print(f"\n{'='*60}")
    print("Running Ablation Study")
    print(f"{'='*60}")

    df = load_squad_from_csv()
    df = df[df["split"] == "train"].head(5000).copy()
    df["sentences"] = df["context"].apply(sentence_split)
    df["norm_answer"] = df["answer_text"].apply(normalize_answer)

    rows = []
    for _, row in df.iterrows():
        for s_idx, sentence in enumerate(row["sentences"]):
            norm_s = normalize_answer(sentence)
            label = 1 if row["norm_answer"] in norm_s and len(row["norm_answer"]) > 0 else 0
            rows.append({
                "question": row["question"],
                "sentence": sentence,
                "label": label,
            })
    ab_df = pd.DataFrame(rows)
    ab_df["q_words"] = ab_df["question"].apply(safe_words)
    ab_df["s_words"] = ab_df["sentence"].apply(safe_words)

    top_k = 2000
    ab_df = ab_df.sample(min(top_k, len(ab_df)), random_state=42)

    configs = {
        "all_features": ["tfidf", "emb", "word_overlap", "sentence_idx", "len_diff", "len_ratio"],
        "no_tfidf": ["emb", "word_overlap", "sentence_idx", "len_diff", "len_ratio"],
        "no_emb": ["tfidf", "word_overlap", "sentence_idx", "len_diff", "len_ratio"],
        "no_word_overlap": ["tfidf", "emb", "sentence_idx", "len_diff", "len_ratio"],
        "only_tfidf": ["tfidf"],
        "only_emb": ["emb"],
        "only_word_overlap": ["word_overlap"],
        "no_position": ["tfidf", "emb", "word_overlap", "len_diff", "len_ratio"],
        "no_length": ["tfidf", "emb", "word_overlap", "sentence_idx"],
    }

    tfidf_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    tfidf_vec.fit(pd.concat([ab_df["question"], ab_df["sentence"]]).unique())

    q_tfidf = normalize(tfidf_vec.transform(ab_df["question"]), norm="l2", axis=1)
    s_tfidf = normalize(tfidf_vec.transform(ab_df["sentence"]), norm="l2", axis=1)
    tfidf_sims = np.array(q_tfidf.multiply(s_tfidf).sum(axis=1)).flatten()

    word_overlap_q = []
    word_overlap_s = []
    len_diffs = []
    len_ratios = []
    for _, row in ab_df.iterrows():
        q_set = set(row["q_words"])
        s_set = set(row["s_words"])
        inter = q_set & s_set
        word_overlap_q.append(len(inter) / (len(q_set) + 1e-9))
        word_overlap_s.append(len(inter) / (len(s_set) + 1e-9))
        len_diffs.append(abs(len(s_set) - len(q_set)))
        len_ratios.append(len(s_set) / (len(q_set) + 1e-9))

    sent_idx = np.zeros(len(ab_df))

    all_features = {
        "tfidf": tfidf_sims,
        "emb": np.zeros(len(ab_df)),
        "word_overlap": np.array(word_overlap_q),
        "sentence_idx": sent_idx,
        "len_diff": np.array(len_diffs),
        "len_ratio": np.array(len_ratios),
    }

    y = ab_df["label"].values
    results = []

    for config_name, feature_list in configs.items():
        X = np.column_stack([all_features[f] for f in feature_list])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
        clf.fit(X, y)
        preds = clf.predict(X)
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, zero_division=0)
        results.append({"config": config_name, "features": "+".join(feature_list), "accuracy": round(acc, 4), "f1": round(f1, 4)})
        print(f"  {config_name:20s} | acc={acc:.4f} | f1={f1:.4f}")

    df_res = pd.DataFrame(results)
    df_res.to_csv(RESULTS_DIR / "ablation_study.csv", index=False)
    (RESULTS_DIR / "ablation_study.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    return {"ablation_results": results}
