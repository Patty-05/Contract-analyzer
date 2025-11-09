from typing import List, Dict, Any, Tuple
import re

# Basic risk heuristics tailored for Indian insurance contracts
HIGH_RISK_KEYWORDS = [
    ("Arbitration outside India", r"arbitration\s+seated\s+outside\s+india|foreign\s+seat\s+of\s+arbitration"),
    ("Foreign governing law", r"governed\s+by\s+(?:laws\s+of\s+)?(?!india)[A-Za-z ]+"),
    ("Exclusion: Act of God broad", r"exclude[s]?\s+(?:all\s+)?acts?\s+of\s+god"),
    ("Unreasonable deductible", r"deductible\s*[:₹Rs\. ]*([₹Rs\. ]?[0-9,]{6,})"),
    ("No claim intimation window", r"claim[s]?\s+must\s+be\s+reported\s+within\s+(?:\d{1,2})\s*hours"),
    ("Jurisdiction exclusive foreign courts", r"exclusive\s+jurisdiction\s+of\s+(?!indian|india)[A-Za-z ]+courts"),
]

REGULATORY_CHECKS = [
    {
        "id": "irdai_free_look",
        "title": "Free-look period (15 days) mentioned",
        "pattern": r"free[-\s]*look\s+period\s*(?:of)?\s*(?:15|15\s*(?:days|calendar\s*days))",
        "severity": "medium",
        "reference": "IRDAI Protection of Policyholders Regulations",
    },
    {
        "id": "irdai_grace_period",
        "title": "Grace period for renewal (15/30 days)",
        "pattern": r"grace\s+period\s*(?:of)?\s*(?:15|30)\s*(?:days|calendar\s*days)",
        "severity": "low",
        "reference": "IRDAI (Health Insurance) Regulations",
    },
    {
        "id": "irdai_ombudsman",
        "title": "Insurance Ombudsman reference",
        "pattern": r"insurance\s+ombudsman",
        "severity": "low",
        "reference": "Redressal of Public Grievances Rules",
    },
]


def run_risk_checks(full_text: str, clauses: List[str], entities: Dict[str, Any]) -> Dict[str, Any]:
    risks: List[Dict[str, Any]] = []

    # Heuristic keyword risks
    for title, pattern in HIGH_RISK_KEYWORDS:
        for i, c in enumerate(clauses):
            if re.search(pattern, c, flags=re.IGNORECASE):
                risks.append({
                    "type": "keyword",
                    "title": title,
                    "clause_index": i,
                    "excerpt": c[:240] + ("..." if len(c) > 240 else ""),
                    "severity": "high" if "Foreign" in title else "medium",
                })

    # Regulatory checks
    for rule in REGULATORY_CHECKS:
        found = False
        for i, c in enumerate(clauses):
            if re.search(rule["pattern"], c, flags=re.IGNORECASE):
                found = True
                break
        if not found:
            risks.append({
                "type": "regulatory",
                "title": f"Missing: {rule['title']}",
                "clause_index": None,
                "excerpt": None,
                "severity": rule["severity"],
                "reference": rule["reference"],
            })

    # Entity sanity checks
    dates = entities.get("dates", {})
    if dates.get("start_date") and dates.get("end_date"):
        # naive sequence check: ensure start <= end (lexical on YYYY-MM-DD)
        if dates["start_date"] > dates["end_date"]:
            risks.append({
                "type": "sanity",
                "title": "Start date is after end date",
                "severity": "high",
            })

    if entities.get("jurisdiction") and re.search(r"(england|new york|singapore)", entities["jurisdiction"], flags=re.IGNORECASE):
        risks.append({
            "type": "jurisdiction",
            "title": "Non-India governing law/jurisdiction detected",
            "value": entities["jurisdiction"],
            "severity": "high",
        })

    return {"risks": risks} 