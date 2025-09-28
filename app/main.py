from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import re

app = FastAPI(title="Fake Job Detector API", version="1.0")

# Load models
# Load models
transformer_model = None
transformer_tokenizer = None

try:
    print("🔄 Loading transformer model...")
    transformer_model = AutoModelForSequenceClassification.from_pretrained('../models/transformer_fake_job_detector')
    transformer_tokenizer = AutoTokenizer.from_pretrained('../models/transformer_fake_job_detector')
    print("✅ Transformer model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading transformer model: {e}")
    print("⚠️  Using rule-based fallback mode")
class JobPosting(BaseModel):
    description: str
    title: str = ""

@app.get("/")
def read_root():
    return {"message": "Fake Job Detector API - Send job descriptions to /predict"}

@app.post("/predict")
def predict_job(job: JobPosting):
    try:
        # Use transformer model for prediction
        if transformer_model:
            inputs = transformer_tokenizer(
                job.description, 
                return_tensors="pt", 
                truncation=True, 
                padding=True, 
                max_length=256
            )
            
            with torch.no_grad():
                outputs = transformer_model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            fake_prob = predictions[0][1].item()
            real_prob = predictions[0][0].item()
            
            result = {
                'prediction': 'FAKE' if fake_prob > 0.5 else 'REAL',
                'fake_probability': round(fake_prob, 3),
                'real_probability': round(real_prob, 3),
                'confidence': round(max(fake_prob, real_prob), 3),
                'model_used': 'transformer'
            }
        else:
            # Fallback to rule-based if model not available
            result = rule_based_prediction(job.description)
            result['model_used'] = 'rule_based'
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def rule_based_prediction(description):
    """Fallback rule-based prediction"""
    fake_indicators = ['immediately', 'urgent', 'work from home', 'no experience', 
                      'high salary', 'quick money', 'easy money', 'guaranteed']
    
    fake_count = sum(1 for word in fake_indicators if word in description.lower())
    fake_prob = min(fake_count / len(fake_indicators), 0.95)
    
    return {
        'prediction': 'FAKE' if fake_prob > 0.3 else 'REAL',
        'fake_probability': round(fake_prob, 3),
        'real_probability': round(1 - fake_prob, 3),
        'confidence': round(max(fake_prob, 1 - fake_prob), 3)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)  # Change to 127.0.0.1