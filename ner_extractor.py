import re
from typing import Dict, Any, List, Tuple
import dateparser

PARTY_REGEXES = [
    r"\b(?:Insured|Policyholder|Proposer|Assured)\s*:\s*([A-Z][\w &.,'-]{2,})",
    r"\b(?:Insurer|Company|Underwriter)\s*:\s*([A-Z][\w &.,'-]{2,})",
]

POLICY_NUMBER_REGEXES = [
    r"\b(?:Policy\s*Number|Policy\s*No\.?|Certificate\s*No\.?)\s*[:#-]?\s*([A-Z0-9\-/]{6,})",
]

DATE_REGEXES = [
    r"\b(?:Policy\s*Period|Coverage\s*Period)\s*:\s*([A-Za-z0-9 ,/-]+?)\s*(?:to|till|until)\s*([A-Za-z0-9 ,/-]+)",
    r"\b(?:Inception|Start\s*Date)\s*:\s*([A-Za-z0-9 ,/-]+)",
    r"\b(?:Expiry|End\s*Date)\s*:\s*([A-Za-z0-9 ,/-]+)",
    r"\b(?:Effective\s*Date)\s*:\s*([A-Za-z0-9 ,/-]+)",
]

AMOUNT_REGEXES = [
    r"\b(?:Sum\s*Insured|SI|Coverage\s*Limit|Policy\s*Limit|Limit\s*of\s*Liability)\s*[:₹Rs\. ]*([₹Rs\. ]?[0-9,]+(?:\.[0-9]{1,2})?)\b",
    r"\b(?:Premium|Annual\s*Premium|Total\s*Premium)\s*[:₹Rs\. ]*([₹Rs\. ]?[0-9,]+(?:\.[0-9]{1,2})?)\b",
    r"\bDeductible\s*[:₹Rs\. ]*([₹Rs\. ]?[0-9,]+(?:\.[0-9]{1,2})?)\b",
]

JURISDICTION_REGEXES = [
    r"\b(?:Jurisdiction|Governing\s*Law|Applicable\s*Law)\s*:\s*([A-Za-z ,.&()/-]{3,})",
    r"\bCourts?\s*at\s*([A-Za-z .,&-]{2,})\s*shall\s*have\s*jurisdiction\b",
]

VEHICLE_REGEXES = [
    r"\bVIN\s*[:#-]?\s*([A-HJ-NPR-Z0-9]{11,17})\b",
    r"\bRegistration\s*No\.?\s*[:#-]?\s*([A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{4})\b",
]

ADDRESS_REGEX = r"\b(?:Address|Registered\s*Office)\s*:\s*([\w ,./#'()-]{10,})"


def _parse_date(text: str) -> str:
    parsed = dateparser.parse(text, settings={"DATE_ORDER": "DMY"})
    return parsed.strftime("%Y-%m-%d") if parsed else text.strip()


def extract_entities(text: str) -> Dict[str, Any]:
    entities: Dict[str, Any] = {
        "parties": {},
        "policy": {},
        "dates": {},
        "financials": {},
        "jurisdiction": None,
        "vehicle": {},
        "addresses": [],
    }

    # Parties
    for rx in PARTY_REGEXES:
        for m in re.finditer(rx, text, flags=re.IGNORECASE):
            label = m.re.pattern.split("\\b")[1].split("|", 1)[0]
            value = m.group(1).strip()
            if "insured" in label.lower() or "policyholder" in label.lower() or "proposer" in label.lower() or "assured" in label.lower():
                entities["parties"]["insured"] = value
            elif "insurer" in label.lower() or "company" in label.lower() or "underwriter" in label.lower():
                entities["parties"]["insurer"] = value

    # Policy number
    for rx in POLICY_NUMBER_REGEXES:
        m = re.search(rx, text, flags=re.IGNORECASE)
        if m:
            entities["policy"]["number"] = m.group(1).strip()
            break

    # Dates
    for rx in DATE_REGEXES:
        for m in re.finditer(rx, text, flags=re.IGNORECASE):
            if m.lastindex == 2:
                entities["dates"]["start_date"] = _parse_date(m.group(1))
                entities["dates"]["end_date"] = _parse_date(m.group(2))
            elif "inception" in m.re.pattern.lower() or "start" in m.re.pattern.lower():
                entities["dates"]["start_date"] = _parse_date(m.group(1))
            elif "expiry" in m.re.pattern.lower() or "end" in m.re.pattern.lower():
                entities["dates"]["end_date"] = _parse_date(m.group(1))
            elif "effective" in m.re.pattern.lower():
                entities["dates"]["effective_date"] = _parse_date(m.group(1))

    # Financials
    for rx in AMOUNT_REGEXES:
        for m in re.finditer(rx, text, flags=re.IGNORECASE):
            label = m.re.pattern
            value = m.group(1).strip()
            if "sum" in label.lower() or "limit" in label.lower():
                entities["financials"].setdefault("limits", []).append(value)
            elif "premium" in label.lower():
                entities["financials"]["premium"] = value
            elif "deductible" in label.lower():
                entities["financials"]["deductible"] = value

    # Jurisdiction
    for rx in JURISDICTION_REGEXES:
        m = re.search(rx, text, flags=re.IGNORECASE)
        if m:
            entities["jurisdiction"] = m.group(1).strip()
            break

    # Vehicle
    for rx in VEHICLE_REGEXES:
        m = re.search(rx, text, flags=re.IGNORECASE)
        if m:
            key = "vin" if "VIN" in rx else "registration_no"
            entities["vehicle"][key] = m.group(1).strip()

    # Addresses
    for m in re.finditer(ADDRESS_REGEX, text, flags=re.IGNORECASE):
        entities["addresses"].append(m.group(1).strip())

    return entities


def summarize_entities(entities: Dict[str, Any]) -> str:
    parts: List[str] = []
    parties = entities.get("parties", {})
    policy = entities.get("policy", {})
    dates = entities.get("dates", {})
    fin = entities.get("financials", {})

    if parties:
        insured = parties.get("insured")
        insurer = parties.get("insurer")
        if insured or insurer:
            parts.append(f"Parties: Insured - {insured or 'N/A'}; Insurer - {insurer or 'N/A'}.")

    if policy.get("number"):
        parts.append(f"Policy No: {policy['number']}")

    if dates:
        sd = dates.get("start_date")
        ed = dates.get("end_date")
        eff = dates.get("effective_date")
        date_bits = []
        if sd:
            date_bits.append(f"Start {sd}")
        if ed:
            date_bits.append(f"End {ed}")
        if eff:
            date_bits.append(f"Effective {eff}")
        if date_bits:
            parts.append("; ".join(date_bits))

    if fin:
        if fin.get("premium"):
            parts.append(f"Premium: {fin['premium']}")
        if fin.get("deductible"):
            parts.append(f"Deductible: {fin['deductible']}")
        if fin.get("limits"):
            parts.append(f"Limits: {', '.join(fin['limits'][:3])}")

    if entities.get("jurisdiction"):
        parts.append(f"Jurisdiction/Governing Law: {entities['jurisdiction']}")

    return " \n".join(parts) if parts else "Key parties and policy details not clearly identified." 