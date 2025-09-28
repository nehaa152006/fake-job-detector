#!/bin/bash

echo "🚀 Deploying Fake Job Detector..."

# Build Docker image
docker build -t fake-job-detector .

# Run container
docker run -d -p 8000:8000 --name job-detector-api fake-job-detector

echo "✅ API deployed at http://localhost:8000"
echo "📚 API Documentation: http://localhost:8000/docs"