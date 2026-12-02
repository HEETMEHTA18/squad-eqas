"""Public Streamlit demo for Squad-EQAS.

This file is intentionally self-contained so it can run on Hugging Face Spaces
(or any Streamlit host) without the rest of the repository. It serves:

  * a known-good SQuAD DistilBERT reference model, and
  * the project's corrected fine-tuned QA checkpoint.

The project checkpoint is published at:
    https://huggingface.co/heetmehta18/squad-eqas-qa
"""
from __future__ import annotations

import html
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

st.set_page_config(page_title="Squad-EQAS — Extractive QA", page_icon="🤖", layout="wide")

MODELS = {
    "Reference SQuAD DistilBERT": "distilbert-base-uncased-distilled-squad",
    "Project fine-tuned DistilBERT": "heetmehta18/squad-eqas-qa",
}

PROJECT_METRICS = {
    "Reference SQuAD DistilBERT": {"em": 0.625, "f1": 0.802},
    "Project fine-tuned DistilBERT": {"em": 0.420, "f1": 0.586},
}

DEFAULT_CTX = (
    "Super Bowl 50 was an American football game to determine the champion of the National Football League "
    "(NFL) for the 2015 season. The American Football Conference (AFC) champion Denver Broncos defeated the "
    "National Football Conference (NFC) champion Carolina Panthers 24-10 to earn their third Super Bowl title. "
    "The game was played on February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at Santa Clara, California."
)
DEFAULT_Q = "Who won Super Bowl 50?"


# ---------------------------------------------------------------------------
# Model loading / inference
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_id)
    model.eval()
    return tokenizer, model


def sentence_split(text: str) -> list[str]:
    text = re.sub(r"(\w+)\.([A-Z])", r"\1. \2", text)
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def best_span(start_logits, end_logits, max_len: int = 40):
    start_probs = torch.softmax(start_logits, dim=-1).cpu().numpy()
    end_probs = torch.softmax(end_logits, dim=-1).cpu().numpy()
    n = len(start_probs)
    best = (0, 0, 0.0)
    for i in range(n):
        for j in range(i, min(i + max_len, n)):
            score = float(start_probs[i] * end_probs[j])
            if score > best[2]:
                best = (i, j, score)
    return best


def predict(question: str, context: str, model_id: str) -> dict:
    tokenizer, model = load_model(model_id)
    sentences = sentence_split(context)
    if not sentences:
        return {"answer": "", "sentence": "", "probability": 0.0, "scores": [], "sentences": []}

    enc = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=384)
    with torch.no_grad():
        out = model(**enc)
    start, end, prob = best_span(out.start_logits[0], out.end_logits[0])
    answer = tokenizer.decode(enc["input_ids"][0][start : end + 1], skip_special_tokens=True).strip()

    scores = []
    for s in sentences:
        s_enc = tokenizer(question, s, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            s_out = model(**s_enc)
        _, _, s_prob = best_span(s_out.start_logits[0], s_out.end_logits[0])
        scores.append(float(s_prob))

    answer_lower = answer.lower()
    sentence_idx = next((i for i, s in enumerate(sentences) if answer_lower and answer_lower in s.lower()), -1)
    if sentence_idx == -1 and scores:
        sentence_idx = int(np.argmax(scores))

    return {
        "answer": answer,
        "sentence": sentences[sentence_idx] if sentence_idx >= 0 else "",
        "probability": float(prob),
        "scores": scores,
        "sentences": sentences,
    }


def highlighted_context(context: str, answer: str) -> str:
    if not answer:
        return f"<div class='context-box'>{html.escape(context)}</div>"
    idx = context.lower().find(answer.lower())
    if idx < 0:
        return f"<div class='context-box'>{html.escape(context)}</div>"
    before = html.escape(context[:idx])
    match = html.escape(context[idx : idx + len(answer)])
    after = html.escape(context[idx + len(answer) :])
    return f"<div class='context-box'>{before}<span class='answer-highlight'>{match}</span>{after}</div>"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
  .stApp { background: #0e1117; color: #fafafa; }
  .block-container { padding-top: 1.2rem; }
  .hero { background: linear-gradient(135deg, #1e3d59, #16324a); padding: 22px; border-radius: 12px; margin-bottom: 18px; }
  .hero h1 { color: #ffc13b !important; margin: 0; font-size: 2.2rem; }
  .hero p { color: #e8eef5 !important; margin: 8px 0 0 0; }
  .answer-card { background: #1e2128; border-left: 5px solid #ffc13b; padding: 16px; border-radius: 8px; margin: 10px 0; }
  .answer-card .answer { color: #ffc13b; font-size: 1.35rem; font-weight: 700; }
  .context-box { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; line-height: 1.65; }
  .answer-highlight { background: #ffc13b; color: #101010; font-weight: 700; padding: 1px 4px; border-radius: 4px; }
  .muted { color: #9aa7b4; font-size: 0.9rem; }
</style>
<div class="hero">
  <h1>🤖 Squad-EQAS — Extractive Question Answering</h1>
  <p>Ask a question about a passage. The model returns the exact answer span from the context.</p>
</div>
""",
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Settings")
    model_label = st.selectbox("Model", list(MODELS.keys()), index=0)
    model_id = MODELS[model_label]
    st.caption(f"`{model_id}`")

    with st.expander("Model quality (SQuAD validation sample)"):
        m = PROJECT_METRICS[model_label]
        st.metric("Exact Match", f"{m['em']:.3f}")
        st.metric("F1", f"{m['f1']:.3f}")
        st.caption("Reference model is the default; the project checkpoint was trained with the corrected span labels.")

    st.divider()
    st.subheader("History")
    if st.session_state.history:
        for i, h in enumerate(reversed(st.session_state.history[-8:])):
            with st.expander(f"{h['question'][:42]}..."):
                st.write(f"**Answer:** {h['answer']}")
                st.caption(f"{h['model']} · {h['prob']*100:.1f}% · {h['time']}")
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("Your answered questions will appear here.")

    st.divider()
    st.caption("Built with Streamlit + PyTorch + Hugging Face Transformers.")

tab_qa, tab_about = st.tabs(["Ask a question", "About / metrics"])

with tab_qa:
    left, right = st.columns([3, 2])
    with left:
        context = st.text_area("Context", value=DEFAULT_CTX, height=180)
        question = st.text_input("Question", value=DEFAULT_Q)
        c1, c2 = st.columns([1, 1])
        ask = c1.button("Extract Answer", type="primary", use_container_width=True)
        c2.caption("Tip: the answer must appear verbatim in the context.")

    with right:
        st.subheader("How it works")
        st.write(
            "The transformer scores every token as a possible **start** and **end** of the answer. "
            "The app then takes the best valid span (`start <= end`) and highlights it in the passage."
        )
        st.info("First request may take a few seconds while the model downloads and warms up.")

    if ask:
        if not question.strip() or not context.strip():
            st.warning("Please provide both a question and a context.")
        else:
            start_t = time.time()
            with st.spinner("Running model..."):
                try:
                    result = predict(question.strip(), context.strip(), model_id)
                except Exception as exc:
                    st.error(f"Model failed to load or run: {exc}")
                    result = None
            elapsed = time.time() - start_t

            if result:
                answer = result["answer"]
                st.markdown(
                    f"""
                    <div class="answer-card">
                      <div class="muted">Answer</div>
                      <div class="answer">{html.escape(answer) if answer else "(no span found)"}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(highlighted_context(context, answer), unsafe_allow_html=True)

                m1, m2, m3 = st.columns(3)
                m1.metric("Confidence", f"{result['probability']*100:.1f}%")
                m2.metric("Latency", f"{elapsed*1000:.0f} ms")
                m3.metric("Sentences", len(result["sentences"]))

                if result["scores"]:
                    st.subheader("Per-sentence score")
                    chart = pd.DataFrame(
                        {"Sentence": [f"S{i+1}" for i in range(len(result["sentences"]))], "Score": result["scores"]}
                    )
                    st.bar_chart(chart, x="Sentence", y="Score", color="#ffc13b")
                    with st.expander("Show sentences"):
                        for i, (s, score) in enumerate(zip(result["sentences"], result["scores"])):
                            st.write(f"**S{i+1}** ({score*100:.1f}%): {s}")

                st.session_state.history.append(
                    {
                        "question": question.strip(),
                        "answer": answer,
                        "prob": result["probability"],
                        "model": model_label,
                        "time": f"{elapsed*1000:.0f} ms",
                        "ts": datetime.now().isoformat(),
                    }
                )

with tab_about:
    st.subheader("What this app demonstrates")
    st.markdown(
        """
- **Extractive QA:** the answer is a span copied from the context, not generated text.
- **Two checkpoints:** a known-good SQuAD reference model and the project's corrected fine-tune.
- **Corrected span labels:** the original project trainer used context-relative indices, which pointed the model at the question. The fixed trainer uses absolute token indices.
- **Measured on the same 200-example validation sample:**

| Model | EM | F1 |
|---|---:|---:|
| Reference SQuAD DistilBERT | 0.625 | 0.802 |
| Project corrected checkpoint | 0.420 | 0.586 |

The project checkpoint was trained on 5k examples for 3 epochs, so it trails the
fully SQuAD-tuned reference model but now predicts answer spans inside the
context (0/200 predictions landed in the question segment).
"""
    )
    st.info(
        "Source code: https://github.com/HEETMEHTA18/squad-eqas  \n"
        "Project checkpoint: https://huggingface.co/heetmehta18/squad-eqas-qa"
    )
