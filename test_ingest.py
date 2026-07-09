"""Smoke test: ingest the sample handbook, retrieve should surface the right page. Run: python test_ingest.py"""
import os

from generate_sample_pdf import generate
from ingest import ingest
from query import retrieve


def demo():
    if not os.path.exists("sample_docs/handbook.pdf"):
        generate()
    ingest("sample_docs/handbook.pdf")

    hits = retrieve("How many PTO days do employees get per year?", k=1)
    assert hits, "expected at least one retrieved chunk"
    assert hits[0]["page"] == 1, f"expected PTO answer on page 1, got page {hits[0]['page']}"
    assert "18" in hits[0]["text"]

    hits = retrieve("How many days per week can employees work remotely?", k=1)
    assert hits[0]["page"] == 2, f"expected remote-work answer on page 2, got page {hits[0]['page']}"

    print("OK: retrieval surfaces the correct source page for each question")


if __name__ == "__main__":
    demo()
