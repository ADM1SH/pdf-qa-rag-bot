"""Streamlit UI: drop in a PDF, ask questions, get cited answers."""
import os

import streamlit as st

import adm_theme

from ingest import ingest
from query import generate_answer, retrieve

st.set_page_config(page_title="PDF Q&A Bot", layout="wide")
adm_theme.apply()
st.title("Smart Document / PDF Q&A Bot")

uploaded = st.file_uploader("Drop a PDF", type="pdf")
if uploaded:
    pdf_path = f"sample_docs/{uploaded.name}"
    with open(pdf_path, "wb") as f:
        f.write(uploaded.getbuffer())
    with st.spinner("Chunking + embedding..."):
        chunks = ingest(pdf_path)
    st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}")

question = st.text_input("Ask a question about the document")
if question and os.path.exists("index/faiss.index"):
    hits = retrieve(question)
    answer = generate_answer(question, hits)
    st.markdown("### Answer")
    with st.container(border=True, key="adm_main"):
        st.write(answer)
    with st.expander("Retrieved passages"):
        for i, h in enumerate(hits):
            with st.container(border=True, key=f"adm_cite_{i}"):
                st.markdown(f"**p{h['page']}** (score {h['score']:.3f}) — {h['text']}")
elif question:
    st.warning("Upload a PDF first, or run `python ingest.py` to index the bundled sample.")
