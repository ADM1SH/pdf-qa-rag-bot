"""PDF -> chunks -> embeddings -> FAISS index."""
import json
import os

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

_MODEL = None


def _model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def load_pdf_pages(pdf_path: str) -> list[dict]:
    reader = PdfReader(pdf_path)
    return [{"page": i + 1, "text": page.extract_text() or ""} for i, page in enumerate(reader.pages)]


def chunk_pages(pages: list[dict], source: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = []
    for page in pages:
        for text in splitter.split_text(page["text"]):
            if text.strip():
                chunks.append({"text": text, "page": page["page"], "source": source})
    return chunks


def build_index(chunks: list[dict]) -> faiss.Index:
    embeddings = _model().encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.asarray(embeddings, dtype="float32"))
    return index


def ingest(pdf_path: str, index_dir: str = "index") -> list[dict]:
    pages = load_pdf_pages(pdf_path)
    chunks = chunk_pages(pages, source=os.path.basename(pdf_path))
    index = build_index(chunks)

    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, f"{index_dir}/faiss.index")
    with open(f"{index_dir}/chunks.json", "w") as f:
        json.dump(chunks, f)

    return chunks


def embed_query(question: str) -> np.ndarray:
    return np.asarray(_model().encode([question], normalize_embeddings=True), dtype="float32")


if __name__ == "__main__":
    chunks = ingest("sample_docs/handbook.pdf")
    print(f"Ingested {len(chunks)} chunks into index/")
