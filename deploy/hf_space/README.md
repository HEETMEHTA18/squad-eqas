---
title: Squad EQAS
emoji: 🤖
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Squad-EQAS — Extractive Question Answering

Public Streamlit demo of the Squad-EQAS project, packaged as a Docker Space so
it runs reliably with PyTorch and Transformers.

- Enter a context passage and a question.
- The model returns the exact answer span and highlights it.
- Choose between a known-good SQuAD reference model and the project's corrected
  fine-tuned checkpoint.

Model quality on the same 200-example SQuAD validation sample:

| Model | EM | F1 |
|---|---:|---:|
| Reference SQuAD DistilBERT | 0.625 | 0.802 |
| Project corrected checkpoint | 0.420 | 0.586 |

Project source: https://github.com/HEETMEHTA18/squad-eqas
