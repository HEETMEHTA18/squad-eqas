#!/bin/bash
# Streamlit Cloud setup — download model at deploy time
pip install -r requirements.txt
python -c "
from transformers import AutoTokenizer, AutoModelForSequenceClassification
model_name = 'distilbert-base-uncased'
AutoTokenizer.from_pretrained(model_name, use_fast=False)
AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
print(f'✓ {model_name} cached')
"
