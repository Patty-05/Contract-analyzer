import pdfplumber

def extract_text_from_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(file_bytes) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            text_parts.append(text)
    return "\n".join(text_parts)

import re

SENTENCE_SPLIT_REGEX = re.compile(r'(?<=[\.!?])\s+(?=[A-Z0-9"\'])')

def split_into_clauses(text: str):
    """Split into clauses using paragraphs + sentence regex."""
    if not text:
        return []
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    clauses = []
    for p in paras:
        pieces = SENTENCE_SPLIT_REGEX.split(p)
        for s in pieces:
            s = s.strip()
            if s:
                clauses.append(s)
    return clauses

CLAUSE_LABELS = {
    "Premium & Payment Terms": ["premium", "payment", "installment", "due"],
    "Coverage Details": ["coverage", "insured", "benefit", "cover"],
    "Exclusions": ["exclude", "not cover", "war", "fraud"],
    "Claims Process": ["claim", "notify", "settlement", "intimation"],
    "Termination & Renewal": ["terminate", "renewal", "expiry"],
}

def classify_clause(clause: str):
    text = clause.lower()
    for label, keywords in CLAUSE_LABELS.items():
        for kw in keywords:
            if kw in text:
                return label
    return "Other"

