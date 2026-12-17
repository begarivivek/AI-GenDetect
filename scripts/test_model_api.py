"""
Test Model Management API endpoints
Run this after starting the backend server
"""

import requests
import json

BASE_URL = "http://localhost:8000/api"

def test_model_api():
    print("=" * 60)
    print("🔧 TESTING MODEL MANAGEMENT API")
    print("=" * 60)
    
    # 1. List all models
    print("\n1️⃣ GET /models/ - List all models")
    try:
        response = requests.get(f"{BASE_URL}/models/")
        if response.status_code == 200:
            models = response.json()
            print(f"   Found {len(models)} models:")
            for model in models:
                active = "✅ ACTIVE" if model['is_active'] else ""
                exists = "📁" if model['checkpoint_exists'] else "❌"
                print(f"   {exists} {model['name']}: {model['accuracy']:.2f}% {active}")
        else:
            print(f"   ❌ Error: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Connection error: {e}")
    
    # 2. Get active model
    print("\n2️⃣ GET /models/active - Get active model")
    try:
        response = requests.get(f"{BASE_URL}/models/active")
        if response.status_code == 200:
            data = response.json()
            print(f"   Active: {data['active_model']}")
            print(f"   Accuracy: {data['accuracy']:.2f}%")
            print(f"   Description: {data['description']}")
        else:
            print(f"   ❌ Error: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Connection error: {e}")
    
    # 3. Get model comparison
    print("\n3️⃣ GET /models/compare - Model comparison")
    try:
        response = requests.get(f"{BASE_URL}/models/compare")
        if response.status_code == 200:
            data = response.json()
            print(f"   Best model: {data['best_model']}")
            print("   All models:")
            for model_name, metrics in data['models'].items():
                print(f"      {model_name}: {metrics.get('best_accuracy', 0):.2f}%")
        else:
            print(f"   ❌ Error: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Connection error: {e}")
    
    # 4. Get performance summary
    print("\n4️⃣ GET /models/performance/summary - Performance summary")
    try:
        response = requests.get(f"{BASE_URL}/models/performance/summary")
        if response.status_code == 200:
            data = response.json()
            print(f"   Best model: {data['best_model']}")
            for model in data['models']:
                best = "🏆" if model['is_best'] else "  "
                print(f"   {best} {model['model']}: {model['accuracy']:.2f}%")
        else:
            print(f"   ❌ Error: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Connection error: {e}")
    
    # 5. Get specific model details
    print("\n5️⃣ GET /models/resnet50 - Model details")
    try:
        response = requests.get(f"{BASE_URL}/models/resnet50")
        if response.status_code == 200:
            data = response.json()
            print(f"   Name: {data['name']}")
            print(f"   Accuracy: {data['accuracy']:.2f}%")
            print(f"   Checkpoint exists: {data['checkpoint_exists']}")
            print(f"   Active: {data['is_active']}")
        else:
            print(f"   ❌ Error: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Connection error: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Model API test completed!")
    print("=" * 60)

if __name__ == "__main__":
    print("\n⚠️  Make sure the backend server is running!")
    print("   Run: python backend/run.py\n")
    input("Press Enter to continue...")
    test_model_api()