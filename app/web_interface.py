from flask import Flask, render_template_string, request
import requests
import json

app = Flask(__name__)

# HTML template for the web interface
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>🔍 Fake Job Detector</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #333;
            text-align: center;
        }
        textarea {
            width: 100%;
            height: 200px;
            padding: 10px;
            border: 2px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
            margin-bottom: 20px;
        }
        button {
            background-color: #007bff;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            font-size: 16px;
            cursor: pointer;
            width: 100%;
        }
        button:hover {
            background-color: #0056b3;
        }
        .result {
            margin-top: 30px;
            padding: 20px;
            border-radius: 5px;
            text-align: center;
            font-size: 18px;
            font-weight: bold;
        }
        .fake {
            background-color: #ffebee;
            color: #c62828;
            border: 2px solid #c62828;
        }
        .real {
            background-color: #e8f5e8;
            color: #2e7d32;
            border: 2px solid #2e7d32;
        }
        .confidence {
            font-size: 14px;
            color: #666;
            margin-top: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 Fake Job Detector</h1>
        <p>Paste a job description below to check if it's legitimate or a scam:</p>
        
        <form method="POST">
            <textarea name="job_description" placeholder="Paste the job description here...">{{ job_description }}</textarea>
            <br>
            <button type="submit">🔍 Check if Fake</button>
        </form>

        {% if result %}
        <div class="result {{ 'fake' if result.prediction == 'FAKE' else 'real' }}">
            <h2>{{ result.prediction }} JOB</h2>
            <div class="confidence">
                Confidence: {{ "%.1f"|format(result.confidence * 100) }}% | 
                Fake Probability: {{ "%.1f"|format(result.fake_probability * 100) }}% |
                Model: {{ result.model_used }}
            </div>
        </div>
        
        <div style="margin-top: 20px;">
            <h3>Analysis:</h3>
            <ul>
                <li><strong>Fake Indicators Found:</strong> {{ result.fake_indicators_count if result.fake_indicators_count else 'N/A' }}</li>
                <li><strong>Real Indicators Found:</strong> {{ result.real_indicators_count if result.real_indicators_count else 'N/A' }}</li>
            </ul>
        </div>
        {% endif %}

        {% if error %}
        <div class="result fake">
            <h2>Error</h2>
            <p>{{ error }}</p>
        </div>
        {% endif %}
    </div>
</body>
</html>
'''

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    error = None
    job_description = ""
    
    if request.method == 'POST':
        job_description = request.form['job_description']
        
        if job_description.strip():
            try:
                # Call your AI API
                response = requests.post(
                    "http://127.0.0.1:8000/predict",
                    json={"description": job_description},
                    timeout=10
                )
                
                if response.status_code == 200:
                    result = response.json()
                    # Add some additional analysis
                    result['fake_indicators_count'] = count_fake_indicators(job_description)
                    result['real_indicators_count'] = count_real_indicators(job_description)
                else:
                    error = f"API Error: {response.status_code}"
                    
            except requests.exceptions.ConnectionError:
                error = "Cannot connect to the AI service. Make sure the API is running on port 8000."
            except Exception as e:
                error = f"Error: {str(e)}"
        else:
            error = "Please enter a job description."
    
    return render_template_string(HTML_TEMPLATE, 
                                result=result, 
                                error=error, 
                                job_description=job_description)

def count_fake_indicators(text):
    fake_words = ['immediately', 'urgent', 'work from home', 'no experience', 'high salary', 
                  'quick money', 'easy money', 'guaranteed', 'immediate start', 'apply now',
                  'limited time', 'hiring now', 'no resume', 'no interview']
    return sum(1 for word in fake_words if word in text.lower())

def count_real_indicators(text):
    real_words = ['experience required', 'qualifications', 'degree', 'skills', 'team', 
                  'professional', 'development', 'career', 'background', 'education',
                  'responsibilities', 'requirements', 'benefits']
    return sum(1 for word in real_words if word in text.lower())

if __name__ == '__main__':
    print("🌐 Starting Web Interface...")
    print("📱 Open your browser and go to: http://127.0.0.1:5000")
    app.run(debug=True, port=5000)