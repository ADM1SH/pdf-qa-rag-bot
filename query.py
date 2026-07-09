"""Retrieve relevant chunks for a question and generate a cited answer.

Answer generation tries, in order: OpenAI (if OPENAI_API_KEY is set), a local
Ollama server (if reachable), then falls back to returning the retrieved
chunks verbatim ("extractive" mode) so the app still answers with zero API
keys and zero network dependency beyond the initial embedding model download.
"""
import json
import os

import faiss
import requests

from ingest import embed_query


def load_index(index_dir: str = "index"):
    index = faiss.read_index(f"{index_dir}/faiss.index")
    with open(f"{index_dir}/chunks.json") as f:
        chunks = json.load(f)
    return index, chunks


def retrieve(question: str, index_dir: str = "index", k: int = 4) -> list[dict]:
    index, chunks = load_index(index_dir)
    query_vec = embed_query(question)
    scores, indices = index.search(query_vec, min(k, len(chunks)))
    return [{**chunks[i], "score": float(scores[0][rank])} for rank, i in enumerate(indices[0]) if i != -1]


def _format_context(retrieved: list[dict]) -> str:
    return "\n\n".join(f"[p{c['page']}] {c['text']}" for c in retrieved)


def _try_openai(question: str, context: str) -> str | None:
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    from openai import OpenAI
    client = OpenAI()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer using only the provided context. Cite page numbers like [p2]."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content


def _try_ollama(question: str, context: str, model: str = "llama3") -> str | None:
    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": f"Answer using only this context, cite page numbers like [p2].\n\nContext:\n{context}\n\nQuestion: {question}",
                "stream": False,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["response"]
    except requests.exceptions.RequestException:
        return None


def generate_answer(question: str, retrieved: list[dict]) -> str:
    context = _format_context(retrieved)
    answer = _try_openai(question, context) or _try_ollama(question, context)
    if answer:
        return answer
    citations = ", ".join(f"p{c['page']}" for c in retrieved)
    return f"(extractive mode — no LLM key/Ollama found, showing top matching passages [{citations}])\n\n{context}"


if __name__ == "__main__":
    q = "How many PTO days do employees get?"
    hits = retrieve(q)
    print(generate_answer(q, hits))
