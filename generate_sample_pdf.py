"""Generates a small fictional employee handbook PDF so the RAG pipeline has
something to ingest and query out of the box, without needing a real document."""
from fpdf import FPDF

PAGES = [
    "Employee Handbook - Section 1: Time Off\n\n"
    "Full-time employees accrue 18 days of paid time off (PTO) per year, "
    "credited monthly. Unused PTO up to 5 days may be carried over into the "
    "next calendar year. PTO requests must be submitted at least 2 weeks in "
    "advance through the HR portal.",

    "Employee Handbook - Section 2: Remote Work\n\n"
    "Employees may work remotely up to 3 days per week with manager approval. "
    "Fully remote arrangements require VP-level sign-off. All remote workers "
    "must be reachable during core hours, 10am to 4pm in their local timezone.",

    "Employee Handbook - Section 3: Expense Reimbursement\n\n"
    "Business expenses under $75 do not require pre-approval but must be "
    "submitted with a receipt within 30 days. Expenses over $75 require "
    "manager pre-approval before the purchase is made. Reimbursements are "
    "processed within 10 business days of submission.",
]


def generate(path: str = "sample_docs/handbook.pdf"):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for page_text in PAGES:
        pdf.add_page()
        pdf.multi_cell(0, 8, page_text)
    pdf.output(path)
    print(f"Wrote {len(PAGES)}-page sample PDF to {path}")


if __name__ == "__main__":
    generate()
