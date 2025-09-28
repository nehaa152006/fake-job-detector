import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from datasets import Dataset
import warnings
warnings.filterwarnings('ignore')

class TransformerJobDetector:
    def __init__(self, model_name="distilbert-base-uncased"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None
        self.is_trained = False
        
    def prepare_data(self, df, sample_frac=1.0):
        """Prepare data for transformer model"""
        # Balance the dataset (optional)
        real_jobs = df[df['fraudulent'] == 0]
        fake_jobs = df[df['fraudulent'] == 1]
        
        # Sample to balance classes
        real_sample = real_jobs.sample(n=min(len(fake_jobs) * 3, len(real_jobs)), random_state=42)
        balanced_df = pd.concat([real_sample, fake_jobs])
        
        # Final sampling if needed
        if sample_frac < 1.0:
            balanced_df = balanced_df.sample(frac=sample_frac, random_state=42)
        
        # Prepare texts and labels
        texts = balanced_df['description'].fillna('').astype(str).tolist()
        labels = balanced_df['fraudulent'].astype(int).tolist()
        
        print(f"Prepared {len(texts)} samples ({sum(labels)} fake, {len(labels)-sum(labels)} real)")
        return texts, labels
    
    def tokenize_data(self, texts, labels, max_length=256):
        """Tokenize the data for transformer"""
        encodings = self.tokenizer(
            texts, 
            truncation=True, 
            padding=True, 
            max_length=max_length,
            return_tensors='pt'
        )
        
        dataset = Dataset.from_dict({
            'input_ids': encodings['input_ids'],
            'attention_mask': encodings['attention_mask'],
            'labels': labels
        })
        
        return dataset
    
    def compute_metrics(self, eval_pred):
        """Compute metrics for evaluation"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
        accuracy = accuracy_score(labels, predictions)
        
        return {
            'accuracy': accuracy,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
    
    def train(self, df, epochs=3, batch_size=16):
        """Train the transformer model"""
        print("🔄 Preparing data for transformer...")
        texts, labels = self.prepare_data(df)
        
        # Split data
        from sklearn.model_selection import train_test_split
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Tokenize
        train_dataset = self.tokenize_data(train_texts, train_labels)
        val_dataset = self.tokenize_data(val_texts, val_labels)
        
        # Initialize model
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, 
            num_labels=2
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir='../models/transformer_results',
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='../models/logs',
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics,
        )
        
        print("🚀 Training transformer model...")
        trainer.train()
        
        # Final evaluation
        eval_results = trainer.evaluate()
        print(f"✅ Training complete! Final validation accuracy: {eval_results['eval_accuracy']:.3f}")
        
        self.is_trained = True
        self.trainer = trainer
        return eval_results
    
    def predict(self, job_description):
        """Predict if a job posting is fake"""
        if not self.is_trained:
            raise Exception("Model not trained yet!")
        
        # Tokenize input
        inputs = self.tokenizer(
            job_description, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=256
        )
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        fake_prob = predictions[0][1].item()
        real_prob = predictions[0][0].item()
        
        return {
            'prediction': 'FAKE' if fake_prob > 0.5 else 'REAL',
            'fake_probability': fake_prob,
            'real_probability': real_prob,
            'confidence': max(fake_prob, real_prob)
        }
    
    def save_model(self, path):
        """Save the trained model"""
        if self.is_trained:
            self.model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)
            print(f"✅ Model saved to {path}")
    
    def load_model(self, path):
        """Load a trained model"""
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.is_trained = True
        print(f"✅ Model loaded from {path}")