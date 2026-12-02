# Enterprise Named Entity Recognition (NER) System

**Author:** Aaqib Ali (BSIT - 8th Semester, University of Gwadar)  
**Hugging Face Model:** [`Aaqib099/ner-distilbert-conll2003`](https://huggingface.co/Aaqib099/ner-distilbert-conll2003)

## Project Purpose
Organizations process high volumes of customer messages, support tickets, emails, and internal reports every day. This project provides an end-to-end Named Entity Recognition (NER) pipeline using a fine-tuned `distilbert-base-uncased` transformer model to automatically extract **Person (`PER`)**, **Organization (`ORG`)**, **Location (`LOC`)**, and **Miscellaneous (`MISC`)** entities.

## Model Performance (CoNLL-2003 Validation)
- **F1 Score:** `0.9357`
- **Precision:** `0.9309`
- **Recall:** `0.9406`
- **Accuracy:** `0.9874`

## Repository Structure
- `app.py` — Streamlit web interface that loads the fine-tuned NER model from Hugging Face Hub and highlights extracted entities.
- `requirements.txt` — Python dependencies required to run the web application.
- `README.md` — Project documentation and setup instructions.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```