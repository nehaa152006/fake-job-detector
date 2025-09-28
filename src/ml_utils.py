import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

class JobMLModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
    
    def prepare_features(self, df):
        """Prepare features for training"""
        # Use text analysis features from Phase 2
        X_numeric = df[['fake_indicators_count', 'real_indicators_count', 
                       'text_length', 'has_salary_promise', 'has_urgency']]
        
        # Use TF-IDF on job descriptions
        X_text = self.vectorizer.fit_transform(df['description'].fillna(''))
        
        # Combine features
        from scipy.sparse import hstack
        X_combined = hstack([X_text, X_numeric])
        
        return X_combined
    
    def train(self, df):
        """Train the model"""
        print("Preparing features...")
        X = self.prepare_features(df)
        y = df['fraudulent']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print("Training Random Forest model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model trained! Test Accuracy: {accuracy:.3f}")
        return X_test, y_test, y_pred
    
    def predict(self, job_description, fake_indicators=0, real_indicators=0, 
                text_length=0, has_salary_promise=0, has_urgency=0):
        """Predict if a job posting is fake"""
        if not self.is_trained:
            raise Exception("Model not trained yet! Call train() first.")
        
        # Prepare single sample
        description_vec = self.vectorizer.transform([job_description])
        numeric_features = np.array([[fake_indicators, real_indicators, 
                                    text_length, has_salary_promise, has_urgency]])
        
        from scipy.sparse import hstack
        sample = hstack([description_vec, numeric_features])
        
        prediction = self.model.predict(sample)[0]
        probability = self.model.predict_proba(sample)[0][1]
        
        return {
            'prediction': 'FAKE' if prediction == 1 else 'REAL',
            'probability': probability,
            'is_fake': prediction == 1
        }
    
    def save_model(self, filepath):
        """Save the trained model"""
        if not self.is_trained:
            raise Exception("Model not trained yet!")
        
        model_data = {
            'vectorizer': self.vectorizer,
            'model': self.model
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        self.vectorizer = model_data['vectorizer']
        self.model = model_data['model']
        self.is_trained = True
        print(f"Model loaded from {filepath}")