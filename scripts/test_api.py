"""
Test API endpoints
"""

import requests
import json
import base64
from PIL import Image
import io
import sys
import os

def test_api():
    """Test all API endpoints"""
    
    BASE_URL = "http://localhost:8000"
    
    print("="*60)
    print("TESTING API ENDPOINTS")
    print("="*60)
    
    # Test root
    print("\n1️⃣ Testing root endpoint...")
    response = requests.get(f"{BASE_URL}/")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    # Test health
    print("\n2️⃣ Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    # Test model info
    print("\n3️⃣ Testing model info...")
    response = requests.get(f"{BASE_URL}/api/predict/info")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    # Test prediction with test image
    print("\n4️⃣ Testing prediction upload...")
    
    # Create a test image
    test_image = Image.new('RGB', (224, 224), color='blue')
    img_bytes = io.BytesIO()
    test_image.save(img_bytes, format='PNG')
    img_bytes = img_bytes.getvalue()
    
    # Upload
    files = {'file': ('test.png', img_bytes, 'image/png')}
    response = requests.post(f"{BASE_URL}/api/predict/upload", files=files)
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"   Prediction: {result['prediction']}")
        print(f"   Confidence: {result['confidence']:.4f}")
        print(f"   Time: {result['processing_time_ms']:.2f}ms")
    else:
        print(f"   Error: {response.text}")
    
    # Test dashboard stats
    print("\n5️⃣ Testing dashboard stats...")
    response = requests.get(f"{BASE_URL}/api/dashboard/stats")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    # Test history
    print("\n6️⃣ Testing history...")
    response = requests.get(f"{BASE_URL}/api/history/")
    print(f"   Status: {response.status_code}")
    history = response.json()
    print(f"   Found {len(history)} records")
    
    print("\n" + "="*60)
    print("✅ API TEST COMPLETED")
    print("="*60)

if __name__ == "__main__":
    # Make sure server is running first
    print("⚠️  Make sure the FastAPI server is running!")
    print("   Run: python backend/run.py")
    input("\nPress Enter to continue...")
    
    test_api()