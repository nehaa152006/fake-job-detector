import requests
import json

# Test the API
test_jobs = [
    "URGENT HIRING! Work from home and earn $10,000 per month. No experience needed!",
    "Senior Software Engineer with 5+ years experience required. Competitive salary.",
    "Data entry clerks needed. Work from home, flexible hours. Earn $5000 monthly."
]

print("🧪 Testing Fake Job Detector API...")
print("="*50)

for i, job_desc in enumerate(test_jobs, 1):
    response = requests.post(
        "http://localhost:8000/predict",
        json={"description": job_desc}
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"Test {i}:")
        print(f"  Prediction: {result['prediction']}")
        print(f"  Confidence: {result['confidence']}")
        print(f"  Fake Probability: {result['fake_probability']}")
        print(f"  Model Used: {result['model_used']}")
        print("-" * 40)
    else:
        print(f"Error: {response.status_code} - {response.text}")