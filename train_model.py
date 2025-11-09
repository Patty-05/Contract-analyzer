from utils import LegalBERTClassifier
import pandas as pd

def train_with_custom_data():
    """Train the model with your own contract data"""
    
    # Initialize the classifier
    classifier = LegalBERTClassifier()
    
    # Example: Load your own training data
    # You can replace this with your actual contract data
    training_data = {
        "clauses": [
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
        ],
        
        "labels": [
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
    }
    
    # Create datasets
    train_dataset, val_dataset = classifier.create_dataset(
        training_data["clauses"], 
        training_data["labels"]
    )
    
    # Train the model
    print("Starting training...")
    trainer = classifier.train_model(train_dataset, val_dataset, num_epochs=5)
    
    # Save the trained model
    classifier.save_model("./trained_legal_bert")
    print("Model trained and saved successfully!")
    
    return classifier

def train_with_csv_data(csv_file_path):
    """Train the model with data from a CSV file"""
    
    # Load data from CSV
    df = pd.read_csv(csv_file_path)
    
    # Assuming CSV has columns: 'clause' and 'label'
    clauses = df['clause'].tolist()
    labels = df['label'].tolist()
    
    # Initialize classifier
    classifier = LegalBERTClassifier()
    
    # Create datasets
    train_dataset, val_dataset = classifier.create_dataset(clauses, labels)
    
    # Train model
    trainer = classifier.train_model(train_dataset, val_dataset, num_epochs=3)
    
    # Save model
    classifier.save_model("./trained_legal_bert")
    print("Model trained and saved!")
    
    return classifier

if __name__ == "__main__":
    # Train with sample data
    trained_classifier = train_with_custom_data()
    
    # Test the trained model
    test_clause = "The premium must be paid annually in advance."
    category, confidence = trained_classifier.predict(test_clause)
    print(f"Test prediction: '{test_clause}' -> {category} (confidence: {confidence:.2%})")