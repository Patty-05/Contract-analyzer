from utils import LegalBERTClassifier
import pandas as pd
import torch

def train_with_10000_dataset():
    """Train the model with clauses_dataset_10000.csv"""
    
    print("📦 Loading clauses_dataset_10000.csv...")
    
    # Load dataset
    df = pd.read_csv("clauses_dataset_10000.csv")
    
    # Display dataset info
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nLabel distribution:")
    print(df["label"].value_counts())
    
    # Extract clauses and labels
    clauses = df["clause"].tolist()
    labels = df["label"].tolist()
    
    print(f"\nTotal clauses: {len(clauses)}")
    print(f"Unique labels: {len(set(labels))}")
    
    # Initialize classifier
    print("\n🚀 Initializing LegalBERTClassifier...")
    classifier = LegalBERTClassifier()
    
    # Create training and validation datasets
    print("📊 Creating training and validation datasets...")
    train_dataset, val_dataset = classifier.create_dataset(clauses, labels)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Train model (you can change num_epochs to 5 or 6 for better accuracy)
    print("\n🧠 Starting model training...")
    trainer = classifier.train_model(train_dataset, val_dataset, num_epochs=4)
    
    # Save trained model
    print("\n💾 Saving trained model...")
    classifier.save_model("./trained_legal_bert_10000")
    
    print("✅ Model trained and saved successfully!")
    
    # Quick test predictions
    print("\n🔍 Testing the trained model...")
    test_clauses = [
        "The premium must be paid annually in advance.",
        "This policy covers fire, theft, and natural disasters.",
        "Claims must be reported within 30 days of the incident.",
        "The policyholder warrants that all information provided is accurate."
    ]
    
    for clause in test_clauses:
        category, confidence = classifier.predict(clause)
        print(f"\n{clause[:60]}... -> {category} (confidence: {confidence:.2%})")
    
    return classifier


if __name__ == "__main__":
    trained_classifier = train_with_10000_dataset()
