import streamlit as st
import requests
import json
import sys
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Set page config
st.set_page_config(
    page_title="Squad-EQAS Extractive QA Demo",
    page_icon="🤖",
    layout="wide"
)

# Header styling
st.markdown("""
<div style="background-color:#1e3d59;padding:20px;border-radius:10px;margin-bottom:25px;">
    <h1 style="color:#ffc13b;text-align:center;margin:0;">Squad-EQAS: Extractive Question Answering System</h1>
    <p style="color:#f5f0e1;text-align:center;font-size:16px;margin:10px 0 0 0;">
        Sentence-level Extractive QA dashboard utilizing fine-tuned transformer models
    </p>
</div>
""", unsafe_allow_html=True)

# Connection configurations
API_URL = "http://127.0.0.1:8000"

# Main panel split
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("📝 Input Context and Question")
    
    default_context = (
        "Super Bowl 50 was an American football game to determine the champion of the National Football League "
        "(NFL) for the 2015 season. The American Football Conference (AFC) champion Denver Broncos defeated the "
        "National Football Conference (NFC) champion Carolina Panthers 24-10 to earn their third Super Bowl title. "
        "The game was played on February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at Santa Clara, California."
    )
    default_question = "Who won Super Bowl 50?"
    
    context = st.text_area("Context Paragraph", value=default_context, height=180)
    question = st.text_input("Question", value=default_question)
    
    submit = st.button("Extract Answer Sentence", type="primary")

with col2:
    st.subheader("⚡ Server Status & Configuration")
    
    # Check server health
    server_online = False
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2)
        if resp.status_code == 200:
            health_data = resp.json()
            server_online = True
            st.success("FastAPI Inference Server: ONLINE")
            st.info(f"Execution Device: `{health_data.get('device', 'unknown')}`")
    except Exception:
        st.warning("FastAPI Inference Server: OFFLINE")
        st.info("The application will fallback to running model inference locally inside Streamlit.")

# Run prediction
if submit:
    if not context.strip() or not question.strip():
        st.error("Please provide both a non-empty context and a question.")
    else:
        with st.spinner("Analyzing context sentences..."):
            if server_online:
                # Call FastAPI REST Server
                try:
                    payload = {"question": question, "context": context}
                    response = requests.post(f"{API_URL}/predict", json=payload)
                    if response.status_code == 200:
                        result = response.json()
                    else:
                        st.error(f"Prediction failed with status code {response.status_code}")
                        result = None
                except Exception as e:
                    st.error(f"Connection error to server: {e}")
                    result = None
            else:
                # Fallback: Run local inference inside Streamlit
                try:
                    from app.server import TOKENIZER, MODEL, DEVICE
                    
                    sentences = [s.strip() for s in context.split('.') if s.strip()]
                    if not sentences:
                        result = {"question": question, "answer_sentence": "", "probability": 0.0, "all_sentences": [], "all_scores": []}
                    else:
                        enc = TOKENIZER([question] * len(sentences), sentences, padding=True, truncation=True, max_length=128, return_tensors="pt")
                        enc = {k: v.to(DEVICE) for k, v in enc.items()}
                        with torch.no_grad():
                            outputs = MODEL(**enc)
                            logits = outputs.logits
                            probs = torch.nn.functional.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                        best_idx = int(np.argmax(probs))
                        result = {
                            "question": question,
                            "answer_sentence": sentences[best_idx],
                            "probability": float(probs[best_idx]),
                            "all_sentences": sentences,
                            "all_scores": probs.tolist()
                        }
                except Exception as ex:
                    st.error(f"Fallback local inference crashed: {ex}")
                    result = None
            
            if result:
                st.markdown("---")
                st.subheader("🎯 Extracted Target Answer")
                
                # Highlight answer sentence in context
                highlighted_context = context
                top_ans = result["answer_sentence"]
                if top_ans:
                    highlighted_context = context.replace(
                        top_ans, f'<span style="background-color: #ffc13b; color: black; font-weight: bold; padding: 2px 5px; border-radius: 4px;">{top_ans}</span>'
                    )
                
                st.markdown(f'<div style="background-color:#ffffff; color:#333333; padding:15px; border-radius:8px; border-left: 5px solid #ffc13b; font-size:16px;">{highlighted_context}</div>', unsafe_allow_html=True)
                
                st.markdown("### Model Predictions Detailed Analysis")
                ans_col, score_col = st.columns(2)
                with ans_col:
                    st.info(f"**Predicted Sentence:**\n\n\"{result['answer_sentence']}\"")
                with score_col:
                    st.metric(label="Model Confidence Score", value=f"{result['probability'] * 100:.2f}%")
                
                # Plot scores bar chart
                if result.get("all_sentences"):
                    st.markdown("#### Sentence Score Distributions")
                    chart_data = {
                        "Sentence Index": [f"S{i+1}: {s[:40]}..." for i, s in enumerate(result["all_sentences"])],
                        "Confidence Score": result["all_scores"]
                    }
                    st.bar_chart(
                        data=chart_data,
                        x="Sentence Index",
                        y="Confidence Score",
                        color="#ff1e56"
                    )
