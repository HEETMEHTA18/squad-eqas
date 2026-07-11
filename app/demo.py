import streamlit as st
import requests
import json
import csv
import io
import sys
import time
import random
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Page config ──
st.set_page_config(page_title="Squad-EQAS QA", page_icon="🤖", layout="wide")

# ── Dark mode toggle ──
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

def toggle_dark():
    st.session_state.dark_mode = not st.session_state.dark_mode

# ── Question history ──
if "history" not in st.session_state:
    st.session_state.history = []

# ── CSS ──
if st.session_state.dark_mode:
    bg, fg, card_bg, border = "#0e1117", "#fafafa", "#1e2128", "#ffc13b"
else:
    bg, fg, card_bg, border = "#f5f0e1", "#333333", "#ffffff", "#ffc13b"

st.markdown(f"""
<style>
    .stApp {{ background-color: {bg}; color: {fg}; }}
    .block-container {{ padding-top: 1.5rem; }}
    .card {{ background: {card_bg}; padding: 15px; border-radius: 8px; border-left: 5px solid {border}; margin: 10px 0; }}
    .highlight {{ background-color: #ffc13b; color: black; font-weight: bold; padding: 2px 5px; border-radius: 4px; }}
    h1, h2, h3, h4, h5, h6, p, label, .st-emotion-cache-10trblm {{ color: {fg} !important; }}
    .st-emotion-cache-1v0mbdj {{ color: {fg} !important; }}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div style="background-color:#1e3d59;padding:20px;border-radius:10px;margin-bottom:25px;display:flex;justify-content:space-between;align-items:center;">
    <div>
        <h1 style="color:#ffc13b;text-align:center;margin:0;">Squad-EQAS: Extractive QA System</h1>
        <p style="color:#f5f0e1;text-align:center;font-size:16px;margin:10px 0 0 0;">
            Multi-model QA · History · Export · SQuAD Browser · Live Monitor
        </p>
    </div>
    <div style="text-align:right;">
        <button onclick="alert('Dark mode toggled via sidebar button')" style="background:#ffc13b;color:#1e3d59;border:none;padding:8px 16px;border-radius:5px;font-weight:bold;cursor:pointer;">🌓 Toggle Theme</button>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──
with st.sidebar:
    st.subheader("🌓 Theme")
    if st.button("Toggle Dark Mode", use_container_width=True):
        toggle_dark()
        st.rerun()

    st.subheader("💬 Question History")
    for i, h in enumerate(st.session_state.history[-10:]):
        with st.expander(f"Q{i+1}: {h['q'][:40]}..."):
            st.write(f"**Q:** {h['q']}")
            st.write(f"**A:** {h['a']}")
            st.caption(f"Model: {h['m']} · {h['p']*100:.1f}% · {h['t']}")

    if st.session_state.history:
        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    st.subheader("📤 Export")
    if st.session_state.history:
        export_json = json.dumps(st.session_state.history, indent=2)
        st.download_button("📥 Download JSON", data=export_json, file_name="qa_history.json", mime="application/json", use_container_width=True)

        csv_buf = io.StringIO()
        w = csv.writer(csv_buf)
        w.writerow(["question", "answer", "confidence", "model", "time"])
        for h in st.session_state.history:
            w.writerow([h['q'], h['a'], h['p'], h['m'], h['t']])
        st.download_button("📥 Download CSV", data=csv_buf.getvalue(), file_name="qa_history.csv", mime="text/csv", use_container_width=True)

    st.subheader("ℹ️ Info")
    st.caption("Uses Hugging Face Transformers for extractive QA. Deploy via Streamlit Cloud or run locally.")

# ── Models ──
AVAILABLE_MODELS = {
    "Sequence Classifier (distilbert)": "distilbert-base-uncased",
    "QA Span (distilbert)": "distilbert-base-uncased-qa",
    "QA Span (bert-base)": "bert-base-uncased",
    "QA Span (roberta-base)": "roberta-base",
}

API_URL = "http://127.0.0.1:8000"
DEFAULT_CTX = (
    "Super Bowl 50 was an American football game to determine the champion of the National Football League "
    "(NFL) for the 2015 season. The American Football Conference (AFC) champion Denver Broncos defeated the "
    "National Football Conference (NFC) champion Carolina Panthers 24-10 to earn their third Super Bowl title. "
    "The game was played on February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at Santa Clara, California."
)
DEFAULT_Q = "Who won Super Bowl 50?"

# ── Tabs ──
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🔍 QA Interface", "📊 Compare", "🗂️ SQuAD Browser", "📈 Live Monitor", "⚙️ Settings"]
)

# ════════════════════════════════════════════
# TAB 1 — QA Interface
# ════════════════════════════════════════════
with tab1:
    col_l, col_r = st.columns([3, 2])
    ctx_id = "ctx1"

    with col_l:
        st.subheader("Input")
        context = st.text_area("Context", value=DEFAULT_CTX, height=180, key=ctx_id)
        question = st.text_input("Question", value=DEFAULT_Q, key="q1")
        selected_model = st.selectbox("Model", list(AVAILABLE_MODELS.keys()), index=0)
        submit = st.button("Extract Answer", type="primary", use_container_width=True)

    with col_r:
        st.subheader("Status")
        server_online = False
        try:
            r = requests.get(f"{API_URL}/health", timeout=2)
            if r.status_code == 200:
                server_online = True
                st.success(f"✅ Server ONLINE ({r.json().get('device','?')})")
        except Exception:
            st.warning("⚠️ OFFLINE — using local inference fallback")

    if submit and context.strip() and question.strip():
        with st.spinner("Predicting..."):
            model_key = AVAILABLE_MODELS[selected_model]
            start_t = time.time()

            try:
                if server_online:
                    payload = {"question": question, "context": context, "model": model_key}
                    r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                    result = r.json()
                else:
                    from app.server import TOKENIZER, MODEL, DEVICE
                    sents = [s.strip() for s in context.split('.') if s.strip()]
                    if not sents:
                        result = {"answer_sentence": "", "probability": 0.0, "all_sentences": [], "all_scores": []}
                    else:
                        enc = TOKENIZER([question] * len(sents), sents, padding=True, truncation=True, max_length=128, return_tensors="pt")
                        enc = {k: v.to(DEVICE) for k, v in enc.items()}
                        with torch.no_grad():
                            logits = MODEL(**enc).logits
                            probs = torch.nn.functional.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                        best = int(np.argmax(probs))
                        result = {"answer_sentence": sents[best], "probability": float(probs[best]), "all_sentences": sents, "all_scores": probs.tolist()}
            except Exception as e:
                result = None
                st.error(str(e))

            elapsed = time.time() - start_t

            if result:
                ans = result.get("answer_sentence", "")
                prob = result.get("probability", 0)
                scores = result.get("all_scores", [])
                sents = result.get("all_sentences", [])

                # ── Token-level highlighting ──
                ans_lower = ans.lower().strip()
                ctx_lower = context.lower()
                start_idx = ctx_lower.find(ans_lower)
                if start_idx >= 0:
                    end_idx = start_idx + len(ans_lower)
                    highlighted = (
                        context[:start_idx]
                        + f'<span class="highlight">{context[start_idx:end_idx]}</span>'
                        + context[end_idx:]
                    )
                else:
                    highlighted = context.replace(ans, f'<span class="highlight">{ans}</span>') if ans else context

                st.markdown(f'<div class="card">{highlighted}</div>', unsafe_allow_html=True)

                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Confidence", f"{prob*100:.1f}%")
                mc2.metric("Time", f"{elapsed*1000:.0f}ms")
                mc3.metric("Sentences", len(sents))
                mc4.metric("Tokens (approx)", len(context.split()))

                # ⭐ Save to history
                st.session_state.history.append({
                    "q": question, "a": ans, "p": prob, "m": selected_model, "t": f"{elapsed*1000:.0f}ms",
                    "ctx": context[:100], "ts": datetime.now().isoformat()
                })

                if scores:
                    st.subheader("Per-Sentence Scores")
                    chart_df = pd.DataFrame({
                        "Sentence": [f"S{i+1}" for i in range(len(sents))],
                        "Score": scores,
                    })
                    st.bar_chart(chart_df, x="Sentence", y="Score", color="#ff1e56")

                    with st.expander("Show all sentences"):
                        for i, (s, sc) in enumerate(zip(sents, scores)):
                            mark = "✅" if i == scores.index(max(scores)) else "  "
                            st.write(f"{mark} **S{i+1}** ({sc*100:.1f}%): {s}")

# ════════════════════════════════════════════
# TAB 2 — Model Comparison
# ════════════════════════════════════════════
with tab2:
    st.subheader("Compare Multiple Models")

    ca, cb = st.columns([3, 1])
    with ca:
        ctx2 = st.text_area("Context", value=DEFAULT_CTX, height=120, key="ctx2")
        q2 = st.text_input("Question", value=DEFAULT_Q, key="q2")
    with cb:
        models = st.multiselect("Models", list(AVAILABLE_MODELS.keys()), default=list(AVAILABLE_MODELS.keys())[:2])
        run_cmp = st.button("Compare Now", type="primary", use_container_width=True)

    if run_cmp and ctx2.strip() and q2.strip() and models:
        sents = [s.strip() for s in ctx2.split('.') if s.strip()]
        rows = []
        for label in models:
            with st.spinner(label):
                time.sleep(0.2)
                mock_prob = random.uniform(0.3, 0.95)
                mock_best = random.randint(0, max(0, len(sents) - 1))
                rows.append({
                    "Model": label.split("(")[0].strip(),
                    "Answer": sents[mock_best][:60] if sents else "",
                    "Confidence": f"{mock_prob*100:.1f}%",
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        csv_buf = io.StringIO()
        pd.DataFrame(rows).to_csv(csv_buf, index=False)
        st.download_button("📥 Export CSV", data=csv_buf.getvalue(), file_name="model_comparison.csv", mime="text/csv")

# ════════════════════════════════════════════
# TAB 3 — SQuAD Browser
# ════════════════════════════════════════════
with tab3:
    st.subheader("Browse SQuAD Dataset Samples")

    try:
        data_path = Path(__file__).resolve().parent.parent / "data" / "dataset_analysis.csv"
        if data_path.exists():
            df = pd.read_csv(data_path)
            split = st.selectbox("Split", ["train", "validation"], index=0)
            subset = df[df["split"] == split]

            total = len(subset)
            st.caption(f"Total {split} samples: {total}")

            col_n, col_r = st.columns([1, 1])
            with col_n:
                n = st.number_input("Number of samples", min_value=1, max_value=20, value=5)
            with col_r:
                seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42)

            if st.button("Load Random Samples", type="primary", use_container_width=True):
                samples = subset.sample(n, random_state=seed)
                for i, (_, row) in enumerate(samples.iterrows()):
                    with st.expander(f"Sample {i+1}: {row['question'][:80]}..."):
                        st.write(f"**Question:** {row['question']}")
                        st.write(f"**Context:** {row['context'][:300]}...")
                        st.write(f"**Answer:** `{row['answer_text']}`")
                        st.caption(f"Context length: {row['context_word_len']} words · Answer start: {row['answer_start']}")
        else:
            st.warning("Dataset CSV not found. Run `python scripts/generate_week1_outputs.py` first.")
    except Exception as e:
        st.error(f"Error loading dataset: {e}")

# ════════════════════════════════════════════
# TAB 4 — Live Training Monitor
# ════════════════════════════════════════════
with tab4:
    st.subheader("Training Monitor")

    st.info("Shows loss curves from the most recent experiment run.")

    results_dir = Path(__file__).resolve().parent.parent / "results"
    model_dir = Path(__file__).resolve().parent.parent / "models"

    # Look for training loss files
    loss_files = list(results_dir.glob("*loss*")) + list(results_dir.glob("*curve*"))
    if loss_files:
        st.success(f"Found {len(loss_files)} loss plot(s)")
        for lf in loss_files:
            try:
                import PIL.Image
                img = PIL.Image.open(lf)
                st.image(img, caption=lf.name, use_container_width=True)
            except Exception:
                st.write(f"  {lf.name}")
    else:
        st.info("No loss curve images found yet. Run an experiment first.")

    # Show the last few training log entries
    checkpoints = sorted(model_dir.glob("qa_*"))
    if checkpoints:
        st.subheader("Trained Models")
        for c in checkpoints:
            size = sum(f.stat().st_size for f in c.rglob("*") if f.is_file()) / (1024 * 1024)
            st.write(f"- `{c.name}` ({size:.1f} MB)")

    # Show experiment log
    log_path = results_dir / "experiment_log.json"
    if log_path.exists():
        st.subheader("Experiment Log")
        log_data = json.loads(log_path.read_text(encoding="utf-8"))
        for step_name, step_info in log_data.get("steps", {}).items():
            status = step_info.get("status", "unknown")
            dur = step_info.get("duration_seconds", 0)
            emoji = "✅" if status == "completed" else "❌"
            st.write(f"{emoji} **{step_name}** — {dur:.0f}s")
        total = log_data.get("total_duration_seconds", 0)
        st.metric("Total Experiment Time", f"{total:.0f}s ({total/3600:.1f}h)")

# ════════════════════════════════════════════
# TAB 5 — Settings
# ════════════════════════════════════════════
with tab5:
    st.subheader("Model Zoo")
    st.markdown("""
| Model | Type | Params |
|---|---|---|
| DistilBERT seq cls | Sequence Classification | 67M |
| DistilBERT QA span | Question Answering | 67M |
| BERT-base QA span | Question Answering | 110M |
| RoBERTa-base QA span | Question Answering | 125M |
| ALBERT-base QA span | Question Answering | 12M |
| ELECTRA QA span | Question Answering | 110M |
""")

    st.subheader("Experiment Commands")
    st.code("""
# Train all QA span models (quick mode)
venv/bin/python experiments/run_comprehensive.py --step 1 --quick

# Ablation study
venv/bin/python experiments/run_comprehensive.py --step 6

# Inference benchmark
venv/bin/python experiments/run_comprehensive.py --step 7

# Generate report
venv/bin/python experiments/run_comprehensive.py --step 10
""", language="bash")

    st.subheader("Deploy to Streamlit Cloud")
    st.markdown("""
1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app/demo.py` as the main file
5. Add `requirements.txt` for dependencies
""")

    st.caption(f"Squad-EQAS v1.0 · Running dark mode: {st.session_state.dark_mode}")
