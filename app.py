"""Streamlit UI: drop in a PDF, ask questions, get cited answers."""
import os

import streamlit as st

from ingest import ingest
from query import generate_answer, retrieve

st.set_page_config(page_title="PDF Q&A Bot", layout="wide")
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
    st.write(answer)
    with st.expander("Retrieved passages"):
        for h in hits:
            st.markdown(f"**p{h['page']}** (score {h['score']:.3f}) — {h['text']}")
elif question:
    st.warning("Upload a PDF first, or run `python ingest.py` to index the bundled sample.")
