import pdfplumber
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
import numpy as np
from datasets import Dataset
import pandas as pd
from transformers import EarlyStoppingCallback
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "macro_f1": f1, "precision": precision, "recall": recall}

def extract_text_from_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(file_bytes) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            text_parts.append(text)
    return "\n".join(text_parts)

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
    "Declarations": ["named insured", "policy number", "policyholder", "insured:", "proposer", "address"],
    "Premium & Payment Terms": ["premium", "payment", "installment", "due", "grace period"],
    "Coverage Details": ["coverage", "covered", "benefit", "sum insured", "limit of liability"],
    "Exclusions": ["exclude", "not cover", "war", "fraud", "pre-existing", "act of god"],
    "Claims Process & Settlement": ["claim", "notify", "settlement", "intimation", "survey", "loss within"],
    "Termination & Renewal": ["terminate", "cancellation", "renewal", "expiry", "lapse"],
    "Definitions": ["means", "refers to", "definition", "shall mean"],
    "Conditions of the Insured": ["warrants", "must maintain", "shall comply", "duty", "obligation"],
    "Limitations & Liability Caps": ["limit", "maximum liability", "cap", "sub-limit", "waiting period"],
    "Dispute Resolution": ["arbitration", "mediation", "conciliation", "dispute"],
    "Governing Law": ["governed by", "applicable law", "jurisdiction"],
    "Miscellaneous": ["entire agreement", "waiver", "severability", "headings"],
}

def classify_clause(clause: str):
    text = clause.lower()
    for label, keywords in CLAUSE_LABELS.items():
        for kw in keywords:
            if kw in text:
                return label
    return "Other"

class LegalBERTClassifier:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("nlpaueb/legal-bert-base-uncased")
        self.model = None
        self.label_to_id = {
            "Declarations": 0,
            "Premium & Payment Terms": 1,
            "Coverage Details": 2,
            "Exclusions": 3,
            "Claims Process & Settlement": 4,
            "Termination & Renewal": 5,
            "Definitions": 6,
            "Conditions of the Insured": 7,
            "Limitations & Liability Caps": 8,
            "Dispute Resolution": 9,
            "Governing Law": 10,
            "Miscellaneous": 11,
        }
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}
        
    def prepare_training_data(self, clauses, labels):
        """Prepare training data for fine-tuning"""
        # Tokenize the clauses
        encodings = self.tokenizer(
            clauses,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Convert labels to IDs
        label_ids = [self.label_to_id[label] for label in labels]
        
        return encodings, torch.tensor(label_ids)
    
    def create_dataset(self, clauses, labels):
        """Create a Hugging Face dataset"""
        # Split data into train and validation
        num_samples = len(labels)
        num_classes = len(set(labels))
        # Ensure validation size is at least the number of classes for stratified split
        default_val = max(num_classes, int(0.2 * num_samples))
        test_size = min(num_samples - num_classes, default_val) if num_samples > num_classes else num_classes
        train_clauses, val_clauses, train_labels, val_labels = train_test_split(
            clauses, labels, test_size=test_size, random_state=42, stratify=labels)
        
        # Tokenize
        train_encodings = self.tokenizer(
            train_clauses,
            truncation=True,
            padding=True,
            max_length=512
        )
        
        val_encodings = self.tokenizer(
            val_clauses,
            truncation=True,
            padding=True,
            max_length=512
        )
        
        # Create datasets
        train_dataset = Dataset.from_dict({
            'input_ids': train_encodings['input_ids'],
            'attention_mask': train_encodings['attention_mask'],
            'labels': [self.label_to_id[label] for label in train_labels]
        })
        
        val_dataset = Dataset.from_dict({
            'input_ids': val_encodings['input_ids'],
            'attention_mask': val_encodings['attention_mask'],
            'labels': [self.label_to_id[label] for label in val_labels]
        })
        
        return train_dataset, val_dataset
    
    def train_model(self, train_dataset, val_dataset, num_epochs=3):
        """Fine-tune the Legal BERT model"""
        # Load model for sequence classification
        if self.model is None:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                "nlpaueb/legal-bert-base-uncased",
                num_labels=len(self.label_to_id)
            )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir='./legal_bert_finetuned',
            num_train_epochs=num_epochs,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            learning_rate=2e-5,
            weight_decay=0.01,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            lr_scheduler_type="linear",
            warmup_ratio=0.06,
            fp16=torch.cuda.is_available(),
            logging_steps=25,
        )
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        
        # Train the model
        trainer.train()
        
        return trainer
    
    def predict(self, text):
        """Make predictions on new text"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train_model() first.")
        
        # Tokenize input
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_class_id = torch.argmax(predictions, dim=-1).item()
            confidence = torch.max(predictions).item()
        
        return self.id_to_label[predicted_class_id], confidence
    
    def save_model(self, path="./legal_bert_model"):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
    
    def load_model(self, path="./legal_bert_model"):
        """Load a trained model"""
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)