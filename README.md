# Smart Document / PDF Q&A Bot (RAG System)

Drop in a PDF (contract, research paper, manual), ask questions in plain
English, get answers with page citations.

## How it works
- `generate_sample_pdf.py` writes a small fictional employee handbook so the
  bot has something to ingest without needing a real document.
- `ingest.py` extracts text per page (`pypdf`), splits it into overlapping
  chunks (`langchain-text-splitters`), embeds each chunk with a local
  `sentence-transformers` model (no API key needed), and stores the vectors
  in a FAISS index alongside the chunk text + page number.
- `query.py` embeds the question, retrieves the top-k nearest chunks, and
  generates an answer. It tries OpenAI (if `OPENAI_API_KEY` is set), then a
  local Ollama server (if running on `localhost:11434`), then falls back to
  returning the retrieved passages verbatim with their page citations —
  so the app fully answers questions with zero LLM configured.
- `app.py` is the Streamlit UI: upload a PDF, ask questions, see the answer
  plus the exact passages/pages it came from.

## Run it
```bash
pip install -r requirements.txt
python generate_sample_pdf.py     # writes sample_docs/handbook.pdf
python test_ingest.py             # smoke test: ingest + retrieve the right page
streamlit run app.py
```

To get LLM-composed (rather than extractive) answers, set `OPENAI_API_KEY`
or run Ollama locally (`ollama serve` + `ollama pull llama3`) before asking
questions.

skipped: LlamaIndex/ChromaDB and a re-ranker — FAISS + sentence-transformers
covers the same retrieval job with fewer moving parts; add a re-ranker
(e.g. cross-encoder) if retrieval precision on longer documents needs it.
