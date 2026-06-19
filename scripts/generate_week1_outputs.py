from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from docx import Document
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
NOTEBOOK_DIR = ROOT / "notebooks"
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"


def ensure_dirs() -> None:
    for directory in [DATA_DIR, NOTEBOOK_DIR, RESULTS_DIR, REPORT_DIR, ROOT / "models", ROOT / "app"]:
        directory.mkdir(parents=True, exist_ok=True)


def safe_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def load_stopwords() -> set[str]:
    try:
        return set(stopwords.words("english"))
    except LookupError:
        return {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "by",
            "for",
            "from",
            "has",
            "he",
            "in",
            "is",
            "it",
            "its",
            "of",
            "on",
            "that",
            "the",
            "to",
            "was",
            "were",
            "will",
            "with",
        }


def records_from_split(dataset_split, split_name: str, tokenizer) -> list[dict]:
    rows = []
    for item in dataset_split:
        question = item["question"] or ""
        context = item["context"] or ""
        answers = item["answers"] or {"text": [], "answer_start": []}
        answer_text = answers["text"][0] if answers.get("text") else ""
        answer_start = answers["answer_start"][0] if answers.get("answer_start") else None

        question_words = safe_words(question)
        context_words = safe_words(context)
        answer_words = safe_words(answer_text)
        encoded = tokenizer(question, context, truncation=False)

        rows.append(
            {
                "split": split_name,
                "id": item["id"],
                "title": item["title"],
                "question": question,
                "context": context,
                "answer_text": answer_text,
                "answer_start": answer_start,
                "question_word_len": len(question_words),
                "context_word_len": len(context_words),
                "answer_word_len": len(answer_words),
                "bert_input_token_len": len(encoded["input_ids"]),
                "exceeds_512_tokens": len(encoded["input_ids"]) > 512,
                "missing_question": not bool(question.strip()),
                "missing_context": not bool(context.strip()),
                "missing_answer": not bool(answer_text.strip()),
            }
        )
    return rows


def describe_series(series: pd.Series) -> dict[str, float]:
    return {
        "min": float(series.min()),
        "max": float(series.max()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std()),
    }


def save_hist(series: pd.Series, title: str, xlabel: str, output_path: Path, bins: int = 50) -> None:
    plt.figure(figsize=(10, 6))
    sns.histplot(series, bins=bins, kde=True, color="#2F6F73")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_top_words(df: pd.DataFrame, output_path: Path) -> list[tuple[str, int]]:
    stop_words = load_stopwords()
    words: list[str] = []
    for text in df["question"].tolist() + df["context"].head(5000).tolist():
        words.extend([word for word in safe_words(text) if word not in stop_words and len(word) > 2])
    top_words = Counter(words).most_common(25)

    words_only = [word for word, _ in top_words]
    counts = [count for _, count in top_words]
    plt.figure(figsize=(11, 7))
    sns.barplot(x=counts, y=words_only, color="#6A8D73")
    plt.title("Top Frequent Words After Stopword Removal")
    plt.xlabel("Frequency")
    plt.ylabel("Word")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return top_words


def simple_tfidf_baseline(example: dict) -> dict[str, object]:
    sentences = sentence_split(example["context"])
    if not sentences:
        return {"prediction": "", "score": 0.0, "sentence_count": 0}
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([example["question"]] + sentences)
    scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
    best_index = int(scores.argmax())
    return {
        "prediction": sentences[best_index],
        "score": float(scores[best_index]),
        "sentence_count": len(sentences),
    }


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, truth: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(truth))


def f1_score(prediction: str, truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(truth).split()
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def create_report_docx(stats: dict, top_words: list[tuple[str, int]], baseline: dict, example: dict) -> None:
    doc = Document()
    doc.add_heading("Week 1 Report - NLP Foundation and SQuAD Dataset Understanding", 0)

    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "Question answering is an NLP task where a system receives a question and a context passage, "
        "then returns the answer. In extractive QA, the answer is copied directly from the context."
    )

    doc.add_heading("2. About SQuAD", level=1)
    doc.add_paragraph(
        "SQuAD is a benchmark dataset for machine reading comprehension. Each record contains a title, "
        "context paragraph, question, answer text, and answer_start character index."
    )

    doc.add_heading("3. Dataset Statistics", level=1)
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Metric"
    hdr[1].text = "Value"
    for key, value in stats.items():
        row = table.add_row().cells
        row[0].text = str(key)
        row[1].text = str(value)

    doc.add_heading("4. Visualizations", level=1)
    for image_name in [
        "question_length_plot.png",
        "context_length_plot.png",
        "answer_length_plot.png",
        "top_frequent_words.png",
    ]:
        doc.add_paragraph(image_name)
        doc.add_picture(str(RESULTS_DIR / image_name), width=None)

    doc.add_heading("5. Observations", level=1)
    observations = [
        "Questions are usually concise compared with contexts.",
        "Answers are short spans, often only a few words.",
        "Some question-context pairs exceed BERT's 512-token input limit and need truncation or sliding windows.",
        "No full BERT training is needed in Week 1; the focus is dataset understanding and baseline intuition.",
    ]
    for item in observations:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("6. Tokenization Understanding", level=1)
    doc.add_paragraph(
        "BERT uses WordPiece tokenization. The QA input format is [CLS] Question [SEP] Context [SEP]. "
        "input_ids store token IDs, attention_mask marks real tokens, and token_type_ids separate question from context."
    )

    doc.add_heading("7. Baseline Understanding", level=1)
    doc.add_paragraph(
        f"Simple TF-IDF baseline selected a context sentence with cosine similarity {baseline['score']:.4f}. "
        "This is not a final QA model, but it explains the retrieval intuition behind finding relevant context."
    )

    doc.add_heading("8. Example", level=1)
    doc.add_paragraph(f"Question: {example['question']}")
    doc.add_paragraph(f"Gold answer: {example['answers']['text'][0]}")
    doc.add_paragraph(f"Baseline selected sentence: {baseline['prediction']}")

    doc.add_heading("9. Challenges Identified", level=1)
    for item in ["Long contexts", "Answer span alignment", "Token limits", "Partial answer evaluation"]:
        doc.add_paragraph(item, style="List Bullet")

    doc.save(REPORT_DIR / "week1_report.docx")


def create_final_txt(stats: dict, top_words: list[tuple[str, int]], baseline: dict, token_demo: dict) -> None:
    lines = [
        "SQUAD-EQAS WEEK 1 - FINAL OUTPUT AND CONCLUSION",
        "",
        "PART 1: WHAT WAS COMPLETED",
        "",
        "Environment and Project Setup",
        "- Created Week 1 project folder structure under Squad-EQAS.",
        "- Added requirements.txt with all required NLP, ML, plotting, notebook, and report libraries.",
        "- Added a reusable generation script for EDA, plots, notebook, baseline, and report creation.",
        "",
        "Dataset Loading",
        "- Loaded the official SQuAD dataset using Hugging Face datasets.",
        f"- Train samples: {stats['train_samples']}",
        f"- Validation samples: {stats['validation_samples']}",
        f"- Total samples analyzed: {stats['total_samples']}",
        "",
        "Dataset Structure Understanding",
        "- Each SQuAD example contains id, title, context, question, answers.text, and answers.answer_start.",
        "- The context is the passage where the answer must be found.",
        "- The question is asked against the context.",
        "- The answer is an extractive span copied directly from the context.",
        "- answer_start is the character index where the answer begins inside the context.",
        "",
        "PART 2: EDA RESULTS",
        "",
        "Question Length Analysis",
        f"- Average question length: {stats['avg_question_words']} words",
        f"- Shortest question length: {stats['min_question_words']} words",
        f"- Longest question length: {stats['max_question_words']} words",
        "",
        "Context Length Analysis",
        f"- Average context length: {stats['avg_context_words']} words",
        f"- Maximum context length: {stats['max_context_words']} words",
        f"- Examples exceeding BERT 512-token limit: {stats['examples_exceeding_512_tokens']}",
        "",
        "Answer Length Analysis",
        f"- Average answer length: {stats['avg_answer_words']} words",
        f"- Maximum answer length: {stats['max_answer_words']} words",
        "- Observation: most answers are short spans, which is why extractive QA predicts start and end positions.",
        "",
        "Missing Value and Noise Analysis",
        f"- Empty questions: {stats['missing_questions']}",
        f"- Empty contexts: {stats['missing_contexts']}",
        f"- Missing answers: {stats['missing_answers']}",
        "- SQuAD is clean compared with raw scraped data, but answer alignment and long contexts still need care.",
        "",
        "Top Frequent Words After Stopword Removal",
        "- " + ", ".join([f"{word} ({count})" for word, count in top_words[:15]]),
        "",
        "PART 3: VISUALIZATIONS CREATED",
        "",
        "- results/question_length_plot.png",
        "- results/context_length_plot.png",
        "- results/answer_length_plot.png",
        "- results/top_frequent_words.png",
        "",
        "PART 4: TOKENIZATION STUDY",
        "",
        "- Tokenizer used: bert-base-uncased",
        "- BERT input format: [CLS] Question [SEP] Context [SEP]",
        f"- Demo token count: {token_demo['token_count']}",
        f"- Demo input_ids length: {token_demo['input_ids_len']}",
        f"- Demo attention_mask length: {token_demo['attention_mask_len']}",
        f"- Demo token_type_ids length: {token_demo['token_type_ids_len']}",
        "- input_ids are numerical token IDs.",
        "- attention_mask tells BERT which positions are real tokens.",
        "- token_type_ids separate the question segment from the context segment.",
        "",
        "PART 5: ANSWER SPAN UNDERSTANDING",
        "",
        "- Extractive QA does not generate a new sentence from scratch.",
        "- The model predicts a start token and end token inside the context.",
        "- The predicted token span is converted back into the final answer text.",
        "- Character-level answer_start from SQuAD must be mapped carefully to token positions after tokenization.",
        "",
        "PART 6: BASELINE UNDERSTANDING",
        "",
        "- Built a simple TF-IDF sentence retrieval baseline.",
        "- The baseline compares the question with each context sentence.",
        "- It selects the sentence with the highest cosine similarity.",
        f"- Example baseline cosine similarity: {baseline['score']:.4f}",
        "- This baseline is not a final QA system, but it gives intuition before transformer fine-tuning.",
        "",
        "PART 7: EVALUATION METRICS",
        "",
        "Exact Match (EM)",
        "- EM is 1 only when the normalized prediction exactly matches the gold answer.",
        "- Example: prediction 'Dhoni' vs gold 'MS Dhoni' gives EM = 0.",
        "",
        "F1 Score",
        "- F1 measures token overlap between prediction and gold answer.",
        "- It gives partial credit when the prediction is not exact but overlaps with the answer.",
        "",
        "PART 8: FILES CREATED",
        "",
        "- notebooks/eda.ipynb",
        "- data/dataset_analysis.csv",
        "- data/dataset_statistics.json",
        "- results/question_length_plot.png",
        "- results/context_length_plot.png",
        "- results/answer_length_plot.png",
        "- results/top_frequent_words.png",
        "- report/week1_report.docx",
        "- report/week1_final_output.txt",
        "",
        "PART 9: VIVA READY ANSWERS",
        "",
        "Q1. Why SQuAD?",
        "- SQuAD is a standard benchmark for machine reading comprehension and extractive question answering.",
        "",
        "Q2. Why tokenization?",
        "- Transformers process token IDs, not raw text, so text must be converted into tokens first.",
        "",
        "Q3. Why does context length matter?",
        "- BERT has a 512-token maximum input length, so long contexts need truncation or sliding-window chunking.",
        "",
        "Q4. Difference between EM and F1?",
        "- EM requires an exact normalized match, while F1 gives partial credit based on token overlap.",
        "",
        "Q5. What is extractive QA?",
        "- Extractive QA finds the answer directly inside the given context passage.",
        "",
        "PART 10: FINAL CONCLUSION",
        "",
        "Week 1 is complete. The SQuAD dataset was loaded, inspected, visualized, and analyzed deeply.",
        "The project now has a clean folder structure, EDA outputs, length analysis, missing value checks, tokenizer study, answer span explanation, baseline retrieval intuition, and report files.",
        "The most important learning is that a QA model receives a question and context together, converts them into BERT tokens, and learns to predict the start and end positions of the answer span inside the context.",
        "This foundation is ready for Week 2, where transformer preprocessing and model fine-tuning can begin.",
    ]
    (REPORT_DIR / "week1_final_output.txt").write_text("\n".join(lines), encoding="utf-8")


def create_notebook(stats: dict, baseline: dict) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell("# Week 1 EDA - SQuAD Dataset Understanding"),
        nbf.v4.new_markdown_cell(
            "This notebook documents the Week 1 workflow: load SQuAD, inspect its JSON-like structure, "
            "perform EDA, visualize text lengths, study BERT tokenization, and build a simple TF-IDF baseline."
        ),
        nbf.v4.new_code_cell(
            "from datasets import load_dataset\n"
            "from transformers import AutoTokenizer\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n\n"
            "dataset = load_dataset('squad')\n"
            "tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')\n"
            "dataset"
        ),
        nbf.v4.new_code_cell("dataset['train'][0]"),
        nbf.v4.new_markdown_cell("## Dataset Statistics"),
        nbf.v4.new_code_cell(
            "df = pd.read_csv('../data/dataset_analysis.csv')\n"
            "df[['question_word_len', 'context_word_len', 'answer_word_len', 'bert_input_token_len']].describe()"
        ),
        nbf.v4.new_code_cell(
            "print('Train samples:', (df['split'] == 'train').sum())\n"
            "print('Validation samples:', (df['split'] == 'validation').sum())\n"
            "print('Examples exceeding 512 tokens:', df['exceeds_512_tokens'].sum())"
        ),
        nbf.v4.new_markdown_cell("## Visualizations"),
        nbf.v4.new_code_cell(
            "for col, title in [\n"
            "    ('question_word_len', 'Question Length Distribution'),\n"
            "    ('context_word_len', 'Context Length Distribution'),\n"
            "    ('answer_word_len', 'Answer Length Distribution'),\n"
            "]:\n"
            "    plt.figure(figsize=(10, 5))\n"
            "    sns.histplot(df[col], bins=50, kde=True)\n"
            "    plt.title(title)\n"
            "    plt.show()"
        ),
        nbf.v4.new_markdown_cell("## Tokenization Study"),
        nbf.v4.new_code_cell(
            "example = dataset['train'][0]\n"
            "tokens = tokenizer(example['question'], example['context'])\n"
            "print(tokens.keys())\n"
            "print(tokenizer.convert_ids_to_tokens(tokens['input_ids'][:40]))"
        ),
        nbf.v4.new_markdown_cell(
            "BERT QA input format is `[CLS] Question [SEP] Context [SEP]`. "
            "`input_ids` are token IDs, `attention_mask` marks real tokens, and `token_type_ids` separates question and context."
        ),
        nbf.v4.new_markdown_cell("## Baseline Result"),
        nbf.v4.new_code_cell(
            f"baseline = {json.dumps(baseline, indent=2)}\n"
            "baseline"
        ),
        nbf.v4.new_markdown_cell(
            "## Conclusion\n"
            "The SQuAD dataset is clean and structured for extractive QA. Most answers are short, "
            "questions are concise, and long contexts create the main preprocessing challenge because BERT has a 512-token limit."
        ),
    ]
    nbf.write(nb, NOTEBOOK_DIR / "eda.ipynb")


def main() -> None:
    ensure_dirs()
    dataset = load_dataset("squad")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    rows = []
    rows.extend(records_from_split(dataset["train"], "train", tokenizer))
    rows.extend(records_from_split(dataset["validation"], "validation", tokenizer))
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "dataset_analysis.csv", index=False)

    save_hist(df["question_word_len"], "Question Length Distribution", "Question length in words", RESULTS_DIR / "question_length_plot.png")
    save_hist(df["context_word_len"], "Context Length Distribution", "Context length in words", RESULTS_DIR / "context_length_plot.png")
    save_hist(df["answer_word_len"], "Answer Length Distribution", "Answer length in words", RESULTS_DIR / "answer_length_plot.png", bins=40)
    top_words = save_top_words(df, RESULTS_DIR / "top_frequent_words.png")

    example = dataset["train"][0]
    baseline = simple_tfidf_baseline(example)
    gold = example["answers"]["text"][0]
    baseline["exact_match_against_sentence"] = exact_match(baseline["prediction"], gold)
    baseline["f1_against_sentence"] = f1_score(baseline["prediction"], gold)

    token_demo_output = tokenizer(example["question"], example["context"])
    token_demo = {
        "token_count": len(token_demo_output.tokens()),
        "input_ids_len": len(token_demo_output["input_ids"]),
        "attention_mask_len": len(token_demo_output["attention_mask"]),
        "token_type_ids_len": len(token_demo_output.get("token_type_ids", [])),
        "first_tokens": token_demo_output.tokens()[:30],
    }

    stats = {
        "train_samples": int((df["split"] == "train").sum()),
        "validation_samples": int((df["split"] == "validation").sum()),
        "total_samples": int(len(df)),
        "avg_question_words": round(float(df["question_word_len"].mean()), 2),
        "min_question_words": int(df["question_word_len"].min()),
        "max_question_words": int(df["question_word_len"].max()),
        "avg_context_words": round(float(df["context_word_len"].mean()), 2),
        "max_context_words": int(df["context_word_len"].max()),
        "avg_answer_words": round(float(df["answer_word_len"].mean()), 2),
        "max_answer_words": int(df["answer_word_len"].max()),
        "examples_exceeding_512_tokens": int(df["exceeds_512_tokens"].sum()),
        "missing_questions": int(df["missing_question"].sum()),
        "missing_contexts": int(df["missing_context"].sum()),
        "missing_answers": int(df["missing_answer"].sum()),
        "question_length_detail": describe_series(df["question_word_len"]),
        "context_length_detail": describe_series(df["context_word_len"]),
        "answer_length_detail": describe_series(df["answer_word_len"]),
        "baseline": baseline,
        "token_demo": token_demo,
    }
    (DATA_DIR / "dataset_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    create_report_docx(stats, top_words, baseline, example)
    create_final_txt(stats, top_words, baseline, token_demo)
    create_notebook(stats, baseline)
    print("Week 1 outputs generated successfully.")
    print(f"Root: {ROOT}")
    print(f"Rows analyzed: {len(df)}")
    print(f"Examples exceeding 512 BERT tokens: {stats['examples_exceeding_512_tokens']}")


if __name__ == "__main__":
    main()
