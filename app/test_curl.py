import requests
import json

def test_with_curl_format():
    """Test the API using the same format as your curl command"""
    
    url = "http://127.0.0.1:8000/predict"
    
    headers = {
        'accept': 'application/json',
        'Content-Type': 'application/json'
    }
    
    data = {
        "description": "URGENT HIRING! Work from home and earn $10,000 per month. No experience needed!",
        "title": "Work from Home Job"
    }
    
    print("🚀 Testing API with curl format...")
    print("URL:", url)
    print("Headers:", headers)
    print("Data:", json.dumps(data, indent=2))
    print("-" * 50)
    
    try:
        response = requests.post(url, headers=headers, json=data)
        
        print(f"Status Code: {response.status_code}")
        print("Response Headers:", dict(response.headers))
        print("\nResponse Body:")
        print(response.text)
        
        if response.status_code == 200:
            result = response.json()
            print("\n🎉 SUCCESS! AI Prediction:")
            print(f"🤖 Prediction: {result.get('prediction', 'N/A')}")
            print(f"📊 Confidence: {result.get('confidence', 'N/A')}")
            print(f"💸 Fake Probability: {result.get('fake_probability', 'N/A')}")
            print(f"✅ Real Probability: {result.get('real_probability', 'N/A')}")
            print(f"🔧 Model Used: {result.get('model_used', 'N/A')}")
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"💥 Exception: {e}")

if __name__ == "__main__":
    test_with_curl_format()