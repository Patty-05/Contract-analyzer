from typing import List, Dict, Any, Tuple
import os
import json
from dataclasses import dataclass

try:
    from sentence_transformers import SentenceTransformer
    import faiss
except Exception:
    SentenceTransformer = None
    faiss = None

DEFAULT_KB = [
    # IRDAI Regulatory Requirements
    {
        "id": "irdai_free_look_15_days",
        "text": "IRDAI mandates a free-look period of at least 15 days for life insurance and 15 days for health insurance policies. During this period, policyholders can cancel the policy and receive a full refund minus medical examination costs and stamp duty charges.",
        "tags": ["regulatory", "policyholder_protection", "free_look", "cancellation", "refund"],
    },
    {
        "id": "irdai_grievance_redressal",
        "text": "Every insurer must provide grievance redressal details and access to the Insurance Ombudsman. Policyholders can file complaints within 3 years of the incident. The ombudsman can award compensation up to ₹20 lakhs.",
        "tags": ["regulatory", "grievance", "ombudsman", "complaints", "compensation"],
    },
    {
        "id": "irdai_portability_health",
        "text": "Health insurance portability allows policyholders to switch insurers without losing continuity benefits. The waiting period for pre-existing conditions is reduced by the time already served with the previous insurer.",
        "tags": ["regulatory", "portability", "health_insurance", "pre_existing", "waiting_period"],
    },
    {
        "id": "irdai_grace_period",
        "text": "IRDAI mandates a grace period of 15 days for monthly premium payments and 30 days for annual payments. During grace period, coverage continues but late fees may apply.",
        "tags": ["regulatory", "grace_period", "premium_payment", "late_fees"],
    },
    
    # Premium and Payment Terms
    {
        "id": "premium_payment_modes",
        "text": "Insurance premiums can be paid through various modes: annual, semi-annual, quarterly, monthly, or single premium. Monthly payments typically have higher total cost due to processing fees.",
        "tags": ["premium", "payment_modes", "frequency", "processing_fees"],
    },
    {
        "id": "premium_cessation",
        "text": "If premium is not paid within the grace period, the policy lapses. For life insurance, there's a revival period of 2-5 years depending on policy type. Health insurance may have shorter revival periods.",
        "tags": ["premium", "lapse", "revival", "grace_period"],
    },
    
    # Coverage Details
    {
        "id": "comprehensive_coverage",
        "text": "Comprehensive motor insurance covers: own damage, third-party liability, personal accident cover, and additional covers like zero depreciation, engine protection, and roadside assistance.",
        "tags": ["motor_insurance", "comprehensive", "third_party", "own_damage", "personal_accident"],
    },
    {
        "id": "health_insurance_coverage",
        "text": "Health insurance typically covers: hospitalization expenses, pre and post hospitalization, day care procedures, ambulance charges, and critical illness benefits. Exclusions include cosmetic surgery, pre-existing conditions during waiting period.",
        "tags": ["health_insurance", "hospitalization", "day_care", "ambulance", "critical_illness"],
    },
    {
        "id": "life_insurance_benefits",
        "text": "Life insurance provides death benefit, maturity benefit, and survival benefits. Additional riders include accidental death benefit, critical illness, and disability income benefit.",
        "tags": ["life_insurance", "death_benefit", "maturity", "survival", "riders"],
    },
    
    # Exclusions
    {
        "id": "motor_insurance_exclusions",
        "text": "Motor insurance excludes: driving under influence, racing, commercial use of private vehicle, damage due to war, nuclear risks, and driving without valid license. Wear and tear, mechanical breakdown are also excluded.",
        "tags": ["motor_insurance", "exclusions", "drunk_driving", "racing", "commercial_use"],
    },
    {
        "id": "health_insurance_exclusions",
        "text": "Health insurance excludes: pre-existing conditions during waiting period, cosmetic surgery, dental treatment (unless specified), mental illness (limited coverage), and treatment outside India unless specified.",
        "tags": ["health_insurance", "exclusions", "pre_existing", "cosmetic", "dental"],
    },
    {
        "id": "act_of_god_exclusion",
        "text": "Act of God events like earthquakes, floods, cyclones are typically excluded from basic policies but can be covered under add-on covers. Some insurers offer natural calamity coverage as optional riders.",
        "tags": ["exclusions", "act_of_god", "natural_calamity", "earthquake", "flood"],
    },
    
    # Claims Process
    {
        "id": "claims_intimation_timeframe",
        "text": "Claims must be intimated within 24-72 hours for motor insurance, 30 days for health insurance, and immediately for life insurance death claims. Late intimation may result in claim rejection or reduced settlement.",
        "tags": ["claims", "intimation", "timeframe", "motor", "health", "life"],
    },
    {
        "id": "claims_documentation",
        "text": "Required documents for claims: claim form, policy copy, FIR (for theft/accident), medical reports (for health), death certificate (for life), repair estimates (for motor), and bills/receipts.",
        "tags": ["claims", "documentation", "claim_form", "medical_reports", "repair_estimates"],
    },
    {
        "id": "claims_settlement_timeframe",
        "text": "IRDAI mandates claim settlement within 30 days of receiving complete documentation. For motor insurance, cashless settlement at network garages is preferred. Health insurance offers cashless treatment at network hospitals.",
        "tags": ["claims", "settlement", "timeframe", "cashless", "network_hospitals"],
    },
    
    # Termination and Renewal
    {
        "id": "policy_cancellation",
        "text": "Policies can be cancelled by insurer for non-payment of premium, fraud, or material misrepresentation. Policyholder can cancel during free-look period or surrender (for life insurance) with applicable charges.",
        "tags": ["cancellation", "surrender", "fraud", "misrepresentation", "charges"],
    },
    {
        "id": "policy_renewal",
        "text": "Motor and health insurance policies are renewable annually. Life insurance policies continue based on premium payment. Renewal premium may increase based on claims experience, age, and inflation.",
        "tags": ["renewal", "annual", "premium_increase", "claims_experience", "age"],
    },
    
    # Definitions
    {
        "id": "sum_insured_definition",
        "text": "Sum Insured is the maximum amount the insurer will pay in case of a claim. It should be adequate to cover the actual value of the asset or potential financial loss. Under-insurance may result in proportional claim settlement.",
        "tags": ["sum_insured", "maximum_amount", "under_insurance", "proportional_settlement"],
    },
    {
        "id": "deductible_definition",
        "text": "Deductible is the amount the policyholder must pay before the insurance coverage kicks in. Higher deductibles result in lower premiums. Compulsory deductible applies to motor insurance as per IRDAI guidelines.",
        "tags": ["deductible", "compulsory", "voluntary", "premium_reduction"],
    },
    {
        "id": "pre_existing_condition",
        "text": "Pre-existing condition is any ailment, disease, or injury that existed before the policy inception. Health insurance policies have a waiting period of 2-4 years for pre-existing conditions.",
        "tags": ["pre_existing", "waiting_period", "health_insurance", "ailment"],
    },
    
    # Conditions of the Insured
    {
        "id": "duty_of_disclosure",
        "text": "Policyholder has a duty to disclose all material facts truthfully. Non-disclosure or misrepresentation can lead to policy cancellation or claim rejection. Material facts include health conditions, occupation, and previous claims.",
        "tags": ["duty_of_disclosure", "material_facts", "non_disclosure", "misrepresentation"],
    },
    {
        "id": "reasonable_care",
        "text": "Policyholder must take reasonable care to prevent loss or damage. For motor insurance, this includes maintaining the vehicle, following traffic rules, and not driving under influence.",
        "tags": ["reasonable_care", "prevention", "vehicle_maintenance", "traffic_rules"],
    },
    
    # Limitations and Liability Caps
    {
        "id": "third_party_liability_limit",
        "text": "Third-party liability for motor insurance is unlimited for death/injury but capped at ₹1 lakh for property damage. However, insurers typically offer higher limits through add-on covers.",
        "tags": ["third_party", "liability", "unlimited", "property_damage", "add_on"],
    },
    {
        "id": "sub_limits",
        "text": "Health insurance policies have sub-limits for specific treatments like room rent (1-2% of sum insured), ICU charges, and specific procedures. These sub-limits are in addition to the overall sum insured.",
        "tags": ["sub_limits", "room_rent", "ICU", "specific_procedures", "health_insurance"],
    },
    
    # Dispute Resolution
    {
        "id": "arbitration_india",
        "text": "Insurance disputes can be resolved through arbitration under the Arbitration and Conciliation Act 2015. The seat of arbitration should preferably be in India. Arbitrators should have insurance domain expertise.",
        "tags": ["arbitration", "disputes", "conciliation_act", "seat_of_arbitration"],
    },
    {
        "id": "consumer_forum",
        "text": "Policyholders can approach Consumer Forums for insurance disputes. District Forum handles claims up to ₹1 crore, State Commission up to ₹10 crores, and National Commission above ₹10 crores.",
        "tags": ["consumer_forum", "district_forum", "state_commission", "national_commission"],
    },
    
    # Governing Law
    {
        "id": "indian_contract_act",
        "text": "Insurance contracts in India are governed by the Indian Contract Act 1872, Insurance Act 1938, and IRDAI regulations. The contract must comply with Indian laws and regulations.",
        "tags": ["governing_law", "contract_act", "insurance_act", "irdai_regulations"],
    },
    {
        "id": "jurisdiction_indian_courts",
        "text": "Insurance disputes should preferably be subject to Indian jurisdiction and Indian courts. Foreign jurisdiction clauses may not be enforceable and could be against public policy.",
        "tags": ["jurisdiction", "indian_courts", "foreign_jurisdiction", "public_policy"],
    },
    
    # Miscellaneous
    {
        "id": "entire_agreement",
        "text": "The insurance policy constitutes the entire agreement between the parties. Any modifications must be in writing and signed by authorized representatives. Verbal promises are not binding.",
        "tags": ["entire_agreement", "modifications", "writing", "verbal_promises"],
    },
    {
        "id": "severability_clause",
        "text": "If any provision of the policy is found invalid or unenforceable, the remaining provisions continue to be valid. This ensures the policy remains effective even if some clauses are struck down.",
        "tags": ["severability", "invalid_provisions", "unenforceable", "remaining_valid"],
    },
    {
        "id": "waiver_clause",
        "text": "Waiver of any provision must be in writing and signed by the insurer. Failure to enforce any provision does not constitute a waiver of that provision or any other provision.",
        "tags": ["waiver", "writing", "failure_to_enforce", "provisions"],
    }
]

def load_comprehensive_kb():
    """Load comprehensive Indian insurance knowledge base"""
    return DEFAULT_KB

def add_contract_specific_kb(contract_text, entities):
    """Add contract-specific knowledge based on extracted entities"""
    contract_kb = []
    
    # Add policy-specific information
    if entities.get('policy', {}).get('number'):
        contract_kb.append({
            "id": f"policy_{entities['policy']['number']}",
            "text": f"Policy {entities['policy']['number']} specific terms and conditions apply as per the contract.",
            "tags": ["policy_specific", "contract_terms"]
        })
    
    # Add jurisdiction-specific info
    if entities.get('jurisdiction'):
        contract_kb.append({
            "id": f"jurisdiction_{entities['jurisdiction']}",
            "text": f"Contract governed by {entities['jurisdiction']} laws and regulations.",
            "tags": ["jurisdiction", "governing_law"]
        })
    
    return contract_kb

@dataclass
class RAGConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    index_path: str = "./kb_index.faiss"
    store_path: str = "./kb_store.json"
    comprehensive_kb_path: str = "./comprehensive_kb.json"
    max_results: int = 5
    similarity_threshold: float = 0.3


class LocalRAG:
    def __init__(self, config: RAGConfig = RAGConfig()):
        self.config = config
        self.model = SentenceTransformer(config.model_name) if SentenceTransformer else None
        self.index = None
        self.docs: List[Dict[str, Any]] = []
        self._load_or_init()

    def _load_or_init(self):
        if os.path.exists(self.config.store_path):
            with open(self.config.store_path, "r", encoding="utf-8") as f:
                self.docs = json.load(f)
        else:
            self.docs = DEFAULT_KB
            with open(self.config.store_path, "w", encoding="utf-8") as f:
                json.dump(self.docs, f, ensure_ascii=False, indent=2)

        if self.model and faiss and os.path.exists(self.config.index_path):
            self.index = faiss.read_index(self.config.index_path)
        elif self.model and faiss:
            self._rebuild_index()

    def _rebuild_index(self):
        if not (self.model and faiss):
            return
        texts = [d["text"] for d in self.docs]
        embs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        dim = embs.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embs)
        faiss.write_index(self.index, self.config.index_path)

    def add_documents(self, new_docs: List[Dict[str, Any]]):
        self.docs.extend(new_docs)
        with open(self.config.store_path, "w", encoding="utf-8") as f:
            json.dump(self.docs, f, ensure_ascii=False, indent=2)
        self._rebuild_index()

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if not (self.model and faiss and self.index):
            # Fallback: return top defaults by simple keyword presence
            scored = []
            for d in self.docs:
                score = sum(q.lower() in d["text"].lower() for q in query.split())
                scored.append((score, d))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [d for _, d in scored[:k]]

        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores, idxs = self.index.search(q_emb, k)
        results = []
        for i in idxs[0]:
            if 0 <= i < len(self.docs):
                results.append(self.docs[i])
        return results


def contextualize_clause(clause: str, rag: LocalRAG) -> Dict[str, Any]:
    refs = rag.retrieve(clause, k=3)
    return {"clause": clause, "references": refs} 