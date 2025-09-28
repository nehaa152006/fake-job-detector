import requests
import json

def test_prediction():
    url = "http://127.0.0.1:8000/predict"
    
    test_jobs = [
        "URGENT HIRING! Work from home and earn $10,000 per month. No experience needed! Immediate start!",
        "Senior Software Engineer with 5+ years experience required. Bachelor's degree in Computer Science preferred.",
        "Quick hiring! Earn money from home with no experience required!",
        "Marketing Manager needed. Must have 7+ years experience and MBA degree."
    ]
    
    print("🚀 TESTING FAKE JOB DETECTOR API")
    print("=" * 60)
    
    for i, job_desc in enumerate(test_jobs, 1):
        print(f"\nTest {i}:")
        print(f"Description: {job_desc[:80]}...")
        
        response = requests.post(url, json={"description": job_desc})
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Prediction: {result['prediction']}")
            print(f"📊 Confidence: {result['confidence']}")
            print(f"🤖 Model: {result['model_used']}")
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
        
        print("-" * 50)

if __name__ == "__main__":
    test_prediction()