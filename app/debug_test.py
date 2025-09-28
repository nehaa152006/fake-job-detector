import requests
import json

def debug_test():
    url = "http://127.0.0.1:8000/predict"
    
    test_data = {
        "description": "URGENT HIRING! Work from home and earn $10,000 per month. No experience needed!",
        "title": "Test Job"
    }
    
    print("🔍 DEBUG TEST - Checking each step...")
    
    try:
        # Test 1: Basic connection
        print("1. Testing connection...")
        response = requests.post(url, json=test_data, timeout=10)
        print(f"   ✅ Connected! Status: {response.status_code}")
        
        # Test 2: Check response headers
        print(f"2. Response headers: {dict(response.headers)}")
        
        # Test 3: Check raw response
        print(f"3. Raw response: {response.text}")
        
        # Test 4: Try to parse JSON
        try:
            result = response.json()
            print("4. ✅ JSON parsed successfully!")
            print(f"   Full response: {json.dumps(result, indent=2)}")
            
            # Check if we have prediction fields
            if 'prediction' in result:
                print("🎉 PREDICTION RECEIVED!")
                print(f"   Prediction: {result['prediction']}")
                print(f"   Confidence: {result.get('confidence', 'N/A')}")
            else:
                print("❌ No prediction in response")
                print(f"   Response keys: {list(result.keys())}")
                
        except json.JSONDecodeError as e:
            print(f"4. ❌ JSON parse error: {e}")
            print(f"   Raw text: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Is it running?")
    except requests.exceptions.Timeout:
        print("❌ Request timeout")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    debug_test()