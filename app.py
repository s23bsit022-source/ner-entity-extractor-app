import html
import pandas as pd
import streamlit as st
from transformers import pipeline

MODEL_ID = "Aaqib099/ner-distilbert-conll2003"

st.set_page_config(page_title="Enterprise NER System | Aaqib Ali", layout="wide")

@st.cache_resource
def load_ner_pipeline():
    return pipeline("ner", model=MODEL_ID, aggregation_strategy="simple")

ENTITY_COLORS = {
    "PER": ("#1d4ed8", "#dbeafe", "Person"),
    "ORG": ("#047857", "#d1fae5", "Organization"),
    "LOC": ("#b45309", "#fef3c7", "Location"),
    "MISC": ("#6d28d9", "#ede9fe", "Miscellaneous"),
}

def render_highlighted_text(text, entities):
    if not entities:
        return f'<div style="padding:16px;border-radius:8px;background:#f8fafc;border:1px solid #e2e8f0;">{html.escape(text)}</div>'
    parts = []
    last_idx = 0
    for ent in sorted(entities, key=lambda x: x['start']):
        start, end = ent['start'], ent['end']
        if start < last_idx:
            continue
        parts.append(html.escape(text[last_idx:start]))
        label = ent['entity_group']
        fg, bg, _ = ENTITY_COLORS.get(label, ('#334155', '#e2e8f0', label))
        span_text = html.escape(text[start:end])
        badge = f'<span style="background:{bg};color:{fg};border:1px solid {fg};padding:2px 6px;border-radius:6px;font-weight:600;margin:0 2px;">{span_text} <small style="font-size:0.75em;opacity:0.85;">[{label}]</small></span>'
        parts.append(badge)
        last_idx = end
    parts.append(html.escape(text[last_idx:]))
    return f'<div style="padding:16px;border-radius:8px;background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;line-height:1.9;font-size:16px;">{"".join(parts)}</div>'

st.title("Enterprise Named Entity Recognition (NER) System")
st.caption("Developed by Aaqib Ali | BSIT 8th Semester (University of Gwadar) | Powered by Aaqib099/ner-distilbert-conll2003")

with st.sidebar:
    st.header("Model Details")
    st.markdown(f"**Hugging Face Repo:** [{MODEL_ID}](https://huggingface.co/{MODEL_ID})")
    st.markdown("**Architecture:** DistilBERT (Encoder-Only)")
    st.markdown("**Validation F1:** `0.9357`")
    st.divider()
    st.subheader("Entity Legend")
    for code, (fg, bg, desc) in ENTITY_COLORS.items():
        st.markdown(f'<span style="background:{bg};color:{fg};padding:3px 8px;border-radius:5px;font-weight:600;">{code}</span> — {desc}', unsafe_allow_html=True)

SAMPLES = {
    "Customer Support Request": "Hello team, Sarah Jenkins from Acme Corp in London reported an outage on Microsoft Azure billing servers this Monday.",
    "Executive Business Report": "During the Q3 summit in Berlin, Google and Siemens announced a joint AI partnership led by Dr. Markus Weber.",
    "Custom Input": ""
}

sample_choice = st.selectbox("Choose a sample business document or enter custom text:", list(SAMPLES.keys()))
user_text = st.text_area("Input Document Text:", value=SAMPLES[sample_choice], height=140)

if st.button("Extract Named Entities", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Loading model from Hugging Face & analyzing text..."):
            ner_pipe = load_ner_pipeline()
            entities = ner_pipe(user_text)

        st.subheader("Detected Entities Highlighted in Context")
        st.markdown(render_highlighted_text(user_text, entities), unsafe_allow_html=True)

        st.subheader("Extracted Entity Table")
        if entities:
            df = pd.DataFrame([
                {
                    "Entity Text": e["word"],
                    "Category": ENTITY_COLORS.get(e["entity_group"], ("", "", e["entity_group"]))[2],
                    "Tag": e["entity_group"],
                    "Confidence": f"{e['score']:.2%}",
                    "Start": e["start"],
                    "End": e["end"]
                }
                for e in entities
            ])
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No named entities were detected in the provided text.")