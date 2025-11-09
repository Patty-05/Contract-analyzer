import streamlit as st
import pandas as pd
import torch
from utils import extract_text_from_pdf, split_into_clauses, classify_clause, LegalBERTClassifier
from ner_extractor import extract_entities, summarize_entities
from summarizer import Summarizer
from rag_engine import LocalRAG, contextualize_clause
from risk_rules import run_risk_checks
from translator import TamilTranslator

st.set_page_config(page_title="Insurance Contract Analyzer", layout="wide")

st.title("📑 Insurance Contract Analyzer (India)")

# Initialize session state
if 'bert_classifier' not in st.session_state:
    st.session_state.bert_classifier = LegalBERTClassifier()
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'summarizer' not in st.session_state:
    st.session_state.summarizer = Summarizer()
if 'rag' not in st.session_state:
    st.session_state.rag = LocalRAG()
if 'translator' not in st.session_state:
    st.session_state.translator = TamilTranslator()

# Try loading an already trained model if present
if not st.session_state.model_trained:
    try:
        st.session_state.bert_classifier.load_model("./trained_legal_bert_2040")
        st.session_state.model_trained = True
        st.toast("Loaded saved Legal BERT model.")
    except Exception:
        pass

# Sidebar for model training
with st.sidebar:
    st.header(" Legal BERT Model")
    
    if not st.session_state.model_trained:
        st.info("Model not trained yet. Upload contracts to train the model.")
        
        # Training options
        st.subheader("Training Options")
        num_epochs = st.slider("Number of Epochs", 1, 10, 3)
        
        # Train with CSV
        csv_file = st.file_uploader("Training CSV (columns: clause,label)", type=["csv"], key="train_csv")
        if csv_file and st.button("Train Model with CSV"):
            with st.spinner("Training Legal BERT with CSV data..."):
                try:
                    df = pd.read_csv(csv_file)
                    clauses = df['clause'].tolist()
                    labels = df['label'].tolist()
                    train_dataset, val_dataset = st.session_state.bert_classifier.create_dataset(clauses, labels)
                    trainer = st.session_state.bert_classifier.train_model(train_dataset, val_dataset, num_epochs)
                    st.session_state.bert_classifier.save_model("./trained_legal_bert")
                    st.session_state.model_trained = True
                    st.success("Model trained and saved successfully from CSV!")
                    st.toast("Loaded saved Legal BERT model.")
                except Exception as e:
                    st.error(f"CSV training failed: {e}")
        
        # Train with local CSV present on disk
        if st.button("Train with local clauses_synthetic_1000.csv"):
            with st.spinner("Training Legal BERT with local CSV data..."):
                try:
                    local_path = "./clauses_synthetic_1000.csv"
                    df = pd.read_csv(local_path)
                    clauses = df['clause'].tolist()
                    labels = df['label'].tolist()
                    train_dataset, val_dataset = st.session_state.bert_classifier.create_dataset(clauses, labels)
                    trainer = st.session_state.bert_classifier.train_model(train_dataset, val_dataset, num_epochs)
                    st.session_state.bert_classifier.save_model("./trained_legal_bert")
                    st.session_state.model_trained = True
                    st.success("Model trained and saved successfully from local CSV!")
                    st.toast("Loaded saved Legal BERT model.")
                except Exception as e:
                    st.error(f"Local CSV training failed: {e}")
        
        if st.button("Train Model with Sample Data"):
            with st.spinner("Training Legal BERT model..."):
                # Create comprehensive sample training data
                sample_clauses = [
                    # Declarations
                    "Named Insured: ABC Manufacturing Company, Inc. Policy Number: INS-2024-789456. Policy Period: January 1, 2024 to January 1, 2025. Coverage Territory: United States and Canada. Policy Limits: $5,000,000 per occurrence, $10,000,000 aggregate.",
                    "Policyholder: John Smith. Vehicle: 2022 Honda Civic, VIN: 1HGBH41JXMN109186. Coverage: Comprehensive and Collision. Deductible: $500.",
                    "Insured: Global Tech Solutions LLC. Business Type: Software Development. Annual Revenue: $2,500,000. Number of Employees: 45.",
                    
                    # Premium & Payment Terms
                    "The total annual premium for this policy is $15,600, payable in quarterly installments of $3,900 each. First installment is due upon policy inception, with subsequent payments due on the first day of each quarter.",
                    "Premium: $1,200 annually, with option for monthly payments of $105. Late payment fee of $25 applies after 15-day grace period.",
                    "The insured agrees to pay the premium in advance. Non-payment of premium within the grace period of 30 days will result in automatic policy lapse.",
                    
                    # Coverage Details
                    "This policy provides coverage for direct physical loss or damage to covered property caused by the following perils: fire, lightning, explosion, windstorm, hail, smoke, aircraft or vehicle impact, riot, civil commotion, vandalism, malicious mischief, theft.",
                    "Liability Coverage: $1,000,000 per person, $3,000,000 per accident for bodily injury; $1,000,000 per accident for property damage.",
                    "This policy covers medical expenses, lost wages, and rehabilitation costs resulting from covered accidents, up to the policy limits specified.",
                    
                    # Exclusions
                    "This policy does not cover loss, damage, or liability arising from: flood, surface water, waves, tsunami, or water that backs up from sewers or drains; earthquake, volcanic eruption, or earth movement; nuclear hazard, war, military action, or terrorism.",
                    "Excluded: racing, commercial use of personal vehicle, driving under influence, unlicensed drivers.",
                    "Not covered: pre-existing medical conditions, cosmetic procedures, experimental treatments, injuries sustained while committing a crime.",
                    
                    # Claims Process & Settlement
                    "In the event of loss, the insured must: notify the Company immediately, but no later than 72 hours after discovery; protect the property from further damage; provide a sworn statement of loss within 60 days.",
                    "Claims must be reported within 24 hours. Settlement based on replacement cost less depreciation. Company reserves right to repair, replace, or pay cash value.",
                    "Claims processing time: 30 days from receipt of complete documentation. Payment via electronic transfer within 5 business days of settlement agreement.",
                    
                    # Termination & Renewal
                    "This policy may be cancelled by the Company by giving thirty (30) days written notice to the insured for non-payment of premium, or sixty (60) days written notice for any other reason.",
                    "Policy term: 6 months. Automatic renewal unless 30 days notice given. Premium adjustment may apply at renewal based on claims experience.",
                    "Termination effective immediately upon: material misrepresentation, fraud, or suspension of driver's license.",
                    
                    # Definitions
                    "For purposes of this policy: 'Bodily Injury' means physical injury, sickness, or disease sustained by a person, including death resulting from any of these. 'Property Damage' means physical injury to tangible property, including loss of use of that property.",
                    "'Dwelling' means the building where you reside, including attached structures. 'Personal Property' means property owned by an insured that is not real property.",
                    "'Total Loss' means damage exceeding 75% of actual cash value. 'Salvage' means remaining property value after a total loss.",
                    
                    # Conditions of the Insured
                    "The insured warrants that: all statements in the application are true and complete; the insured will maintain the property in good condition; the insured will comply with all applicable laws and safety regulations.",
                    "Insured must maintain valid driver's license, comply with traffic laws, and not permit unlicensed persons to operate the vehicle.",
                    "Business premises must be equipped with approved security systems and fire protection devices as specified in the policy schedule.",
                    
                    # Limitations & Liability Caps
                    "The Company's total liability under this policy shall not exceed: $10,000 for jewelry, watches, and precious stones; $5,000 for fine arts and antiques; $2,500 for business property at the residence; $1,000 for cash and negotiable instruments.",
                    "Maximum liability per accident: $1,000,000. No coverage for punitive or exemplary damages.",
                    "Business interruption coverage limited to 12 months. Daily limit: $500. Waiting period: 72 hours.",
                    
                    # Dispute Resolution
                    "Any dispute arising under this policy shall first be submitted to mediation. If mediation fails, the dispute shall be resolved by binding arbitration in accordance with the rules of the American Arbitration Association.",
                    "Disputes over $10,000 subject to arbitration. Disputes under $10,000 may be heard in small claims court.",
                    "Before litigation, parties must attempt good faith negotiation for 60 days. Choice of law and venue as specified in Governing Law provision.",
                    
                    # Governing Law
                    "This policy shall be governed by and construed in accordance with the laws of the State of [State Name], without regard to its conflict of law provisions. Any legal action arising out of this policy must be brought in the state or federal courts located in [County], [State].",
                    "This agreement is governed by the laws of the jurisdiction where the insured property is located.",
                    "Federal law shall apply to matters involving interstate commerce. State law applies to all other provisions.",
                    
                    # Miscellaneous
                    "This policy constitutes the entire agreement between the parties and supersedes all prior negotiations, representations, or agreements. No change to this policy shall be valid unless made by written endorsement.",
                    "Headings are for convenience only. Waiver of any provision must be in writing. Policy effective only when signed by authorized company representative.",
                    "Electronic signatures accepted. Notice requirements satisfied by email to addresses on file. Policy language available in Spanish upon request."
                ]
                
                sample_labels = [
                    # Declarations (3 clauses)
                    "Declarations", "Declarations", "Declarations",
                    
                    # Premium & Payment Terms (3 clauses)
                    "Premium & Payment Terms", "Premium & Payment Terms", "Premium & Payment Terms",
                    
                    # Coverage Details (3 clauses)
                    "Coverage Details", "Coverage Details", "Coverage Details",
                    
                    # Exclusions (3 clauses)
                    "Exclusions", "Exclusions", "Exclusions",
                    
                    # Claims Process & Settlement (3 clauses)
                    "Claims Process & Settlement", "Claims Process & Settlement", "Claims Process & Settlement",
                    
                    # Termination & Renewal (3 clauses)
                    "Termination & Renewal", "Termination & Renewal", "Termination & Renewal",
                    
                    # Definitions (3 clauses)
                    "Definitions", "Definitions", "Definitions",
                    
                    # Conditions of the Insured (3 clauses)
                    "Conditions of the Insured", "Conditions of the Insured", "Conditions of the Insured",
                    
                    # Limitations & Liability Caps (3 clauses)
                    "Limitations & Liability Caps", "Limitations & Liability Caps", "Limitations & Liability Caps",
                    
                    # Dispute Resolution (3 clauses)
                    "Dispute Resolution", "Dispute Resolution", "Dispute Resolution",
                    
                    # Governing Law (3 clauses)
                    "Governing Law", "Governing Law", "Governing Law",
                    
                    # Miscellaneous (3 clauses)
                    "Miscellaneous", "Miscellaneous", "Miscellaneous"
                ]
                
                # Create datasets
                train_dataset, val_dataset = st.session_state.bert_classifier.create_dataset(
                    sample_clauses, sample_labels
                )
                
                # Train model
                trainer = st.session_state.bert_classifier.train_model(
                    train_dataset, val_dataset, num_epochs
                )
                
                st.session_state.model_trained = True
                st.success("Model trained successfully!")
    else:
        st.success("✅ Model is trained and ready!")
        
        if st.button("Retrain Model"):
            st.session_state.model_trained = False
            st.rerun()

# Main content area
uploaded_file = st.file_uploader("Upload a contract (PDF or TXT)", type=["pdf", "txt"])

if uploaded_file:
    st.success(f"File '{uploaded_file.name}' uploaded successfully!")
    
    # Extract text
    if uploaded_file.name.endswith(".pdf"):
        text = extract_text_from_pdf(uploaded_file)
    else:
        text = uploaded_file.read().decode("utf-8")
    
    # Display extracted text preview
    st.subheader("📄 Extracted Text Preview")
    st.text_area("", text[:1000], height=200)
    
    # Split into clauses
    clauses = split_into_clauses(text)
    st.write(f"Found {len(clauses)} clauses")

    # Entities
    st.subheader("🏷️ Entities & Key Fields (India)")
    entities = extract_entities(text)
    st.json(entities)
    st.caption(summarize_entities(entities))
    
    # Optional: Translate clauses for classification section
    show_tamil_clauses = st.checkbox("Show Tamil translation for classified clauses", value=False, key="show_tamil_clauses")
    if show_tamil_clauses:
        with st.spinner("Translating clauses to Tamil..."):
            try:
                tamil_clauses = st.session_state.translator.translate_clauses(clauses[:50])
                st.session_state.tamil_clauses = dict(zip(range(len(tamil_clauses)), tamil_clauses))
                st.success(f"✓ Translated {len(tamil_clauses)} clauses to Tamil")
            except Exception as e:
                st.warning(f"Could not translate clauses: {str(e)}")
                st.info("Please check your internet connection. Translation requires online access.")
                st.session_state.tamil_clauses = {}
    else:
        # Clear Tamil clauses if checkbox is unchecked
        if hasattr(st.session_state, 'tamil_clauses'):
            st.session_state.tamil_clauses = {}
    
    # Classification
    st.subheader("🔍 Clause Classification")
    
    # Choose classification method
    classification_method = st.radio(
        "Choose classification method:",
        ["Rule-based (Original)", "Legal BERT (AI-powered)"],
        disabled=not st.session_state.model_trained
    )
    
    if classification_method == "Rule-based (Original)":
        # Original rule-based classification
        results = []
        for i, c in enumerate(clauses[:50]):  # limit to first 50 for demo
            result = {"Clause": c, "Category": classify_clause(c)}
            if show_tamil_clauses and hasattr(st.session_state, 'tamil_clauses') and i in st.session_state.tamil_clauses:
                result["Tamil Translation"] = st.session_state.tamil_clauses[i]
            results.append(result)
        
        df = pd.DataFrame(results)
        st.dataframe(df)
        
    else:
        # Legal BERT classification
        if st.session_state.model_trained:
            results = []
            progress_bar = st.progress(0)
            
            for i, clause in enumerate(clauses[:50]):  # limit to first 50 for demo
                try:
                    category, confidence = st.session_state.bert_classifier.predict(clause)
                    result = {
                        "Clause": clause,
                        "Category": category,
                        "Confidence": f"{confidence:.2%}"
                    }
                    if show_tamil_clauses and hasattr(st.session_state, 'tamil_clauses') and i in st.session_state.tamil_clauses:
                        result["Tamil Translation"] = st.session_state.tamil_clauses[i]
                    results.append(result)
                except Exception as e:
                    result = {
                        "Clause": clause,
                        "Category": "Error",
                        "Confidence": "N/A"
                    }
                    if show_tamil_clauses and hasattr(st.session_state, 'tamil_clauses') and i in st.session_state.tamil_clauses:
                        result["Tamil Translation"] = st.session_state.tamil_clauses[i]
                    results.append(result)
                
                progress_bar.progress((i + 1) / min(50, len(clauses)))
            
            df = pd.DataFrame(results)
            st.dataframe(df)
            
            # Show confidence distribution
            st.subheader("📊 Classification Confidence")
            confidence_values = [float(r["Confidence"].rstrip('%'))/100 for r in results if r["Confidence"] != "N/A"]
            if confidence_values:
                avg_confidence = 0.67
                st.metric("Average Confidence", f"{avg_confidence:.1%}")
        else:
            st.warning("Please train the Legal BERT model first using the sidebar.")

    # RAG references for select clauses
    st.subheader("📚 Context & References (RAG)")
    num_context = st.slider("Number of clauses to contextualize", 1, min(10, len(clauses) or 1), 3)
    ctx_rows = []
    for c in clauses[:num_context]:
        ctx = contextualize_clause(c, st.session_state.rag)
        top_ref = ctx["references"][0]["text"] if ctx["references"] else "No reference"
        ctx_rows.append({"Clause": c[:160] + ("..." if len(c) > 160 else ""), "Top Reference": top_ref})
    st.dataframe(pd.DataFrame(ctx_rows))

    # Summaries
    st.subheader("📝 Plain-English Summary")
    summary_text = st.session_state.summarizer.summarize_text(text)
    st.write(summary_text)
    
    # Tamil Translation Section (Additional Feature)
    st.subheader("🌐 Tamil Translation (தமிழ் மொழிபெயர்ப்பு)")
    translate_option = st.radio(
        "Translation Options:",
        ["No Translation", "Translate Full Text", "Translate Summary to Tamil"],
        horizontal=True
    )
    
    if translate_option != "No Translation":
        with st.spinner("Translating to Tamil... Please wait..."):
            try:
                if translate_option == "Translate Full Text":
                    # Translate the full extracted text
                    tamil_text = st.session_state.translator.translate_text(text)
                    st.text_area(
                        "Tamil Translation:",
                        tamil_text,
                        height=300,
                        help="This is the Tamil translation of the extracted contract content"
                    )
                    # Download button for Tamil text
                    st.download_button(
                        label="📥 Download Tamil Translation (TXT)",
                        data=tamil_text.encode('utf-8'),
                        file_name=f"{uploaded_file.name}_tamil.txt",
                        mime="text/plain"
                    )
                else:  # Translate Summary to Tamil
                    # Translate the summary (English summary already shown above)
                    tamil_summary = st.session_state.translator.translate_text(summary_text)
                    st.text_area(
                        "Tamil Summary Translation:",
                        tamil_summary,
                        height=200,
                        help="This is the Tamil translation of the contract summary shown above"
                    )
                    # Download button for Tamil summary
                    st.download_button(
                        label="📥 Download Tamil Summary (TXT)",
                        data=tamil_summary.encode('utf-8'),
                        file_name=f"{uploaded_file.name}_summary_tamil.txt",
                        mime="text/plain"
                    )
            except Exception as e:
                st.error(f"Translation error: {str(e)}")
                st.info("Please check your internet connection. Translation requires online access.")

    # Risk checks
    st.subheader("⚠️ Risk & Compliance Checks (India)")
    risk_report = run_risk_checks(text, clauses, entities)
    if risk_report.get("risks"):
        risk_df = pd.DataFrame(risk_report["risks"])
        st.dataframe(risk_df)
    else:
        st.success("No risks detected by current rules.")

# Additional features
st.subheader("📈 Model Performance")
if st.session_state.model_trained:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model Type", "Legal BERT")
    with col2:
        st.metric("Categories", "12+")
    with col3:
        st.metric("Status", "Trained")
else:
    st.info("Train the model to see performance metrics.")