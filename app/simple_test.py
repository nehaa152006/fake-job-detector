import requests
import json

def test_api():
    # Test the API with a simple job description
    test_data = {
        "description": "URGENT HIRING! Work from home and earn $10,000 per month. No experience needed! Immediate start!"
    }
    
    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=test_data)
        
        if response.status_code == 200:
            result = response.json()
            print("🎉 API TEST SUCCESSFUL!")
            print("=" * 50)
            print(f"Job Description: {test_data['description'][:100]}...")
            print(f"🤖 Prediction: {result['prediction']}")
            print(f"📊 Confidence: {result['confidence']}")
            print(f"💸 Fake Probability: {result['fake_probability']}")
            print(f"✅ Real Probability: {result['real_probability']}")
            print(f"🔧 Model Used: {result['model_used']}")
        else:
            print(f"❌ API Error: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the server is running!")
        print("💡 Run this command first: python main.py")

if __name__ == "__main__":
    test_api()