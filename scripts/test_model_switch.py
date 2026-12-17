"""
Test model switching functionality
"""

import requests
import json
from PIL import Image
import io

BASE_URL = "http://localhost:8000/api"

def test_model_switching():
    print("=" * 60)
    print("🔄 TESTING MODEL SWITCHING")
    print("=" * 60)
    
    # 1. Check current active model
    print("\n1️⃣ Current active model:")
    response = requests.get(f"{BASE_URL}/models/active")
    if response.status_code == 200:
        data = response.json()
        print(f"   Active: {data['active_model']} ({data['accuracy']:.2f}%)")
    
    # 2. List all models
    print("\n2️⃣ Available models:")
    response = requests.get(f"{BASE_URL}/models/")
    for model in response.json():
        print(f"   • {model['name']}: {model['accuracy']:.2f}%")
    
    # 3. Switch to ResNet50
    print("\n3️⃣ Switching to ResNet50...")
    response = requests.post(
        f"{BASE_URL}/models/switch",
        json={"model_name": "resnet50"}
    )
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ {data['message']}")
    else:
        print(f"   ❌ Error: {response.status_code} - {response.text}")
    
    # 4. Verify switch
    print("\n4️⃣ Verifying switch:")
    response = requests.get(f"{BASE_URL}/models/active")
    if response.status_code == 200:
        data = response.json()
        print(f"   Active: {data['active_model']} ({data['accuracy']:.2f}%)")
    
    # 5. Test prediction with new model
    print("\n5️⃣ Testing prediction with ResNet50...")
    with open("test_images/Karthik.png", "rb") as f:
        files = {"file": ("Karthik.png", f, "image/png")}

        response = requests.post(f"{BASE_URL}/predict/upload", files=files)
        print("STATUS:", response.status_code)
        print("RESPONSE:", response.text)
    
    if response.status_code == 200:
        result = response.json()
        print(f"   Prediction: {result['prediction']}")
        print(f"   Confidence: {result['confidence']:.4f}")
        print(f"   Model: {result.get('model_version', 'unknown')}")
        print(f"   Model Accuracy: {result.get('model_accuracy', 0):.2f}%")
    else:
        print(f"   ❌ Prediction error: {response.status_code}")
    
    # 6. Switch back to EfficientNet
    print("\n6️⃣ Switching back to EfficientNet...")
    response = requests.post(
        f"{BASE_URL}/models/switch",
        json={"model_name": "efficientnet"}
    )
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ {data['message']}")
    
    print("\n" + "=" * 60)
    print("✅ Model switching test completed!")
    print("=" * 60)

if __name__ == "__main__":
    print("⚠️ Make sure backend server is running!\n")
    input("Press Enter to continue...")
    test_model_switching()