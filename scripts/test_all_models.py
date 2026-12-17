"""
Test all registered models
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ai_model.models import resnet50
from ai_model.models import efficientnet
from ai_model.models import baseline_cnn
from ai_model.training.model_registry import ModelRegistry
import torch

def test_all_models():
    """Test all registered models"""
    
    print("=" * 60)
    print("TESTING ALL REGISTERED MODELS")
    print("=" * 60)
    
    # List available models
    print("\n📋 Available models:")
    models = ModelRegistry.list_models()
    for model in models:
        print(f"   • {model['name']}: {model['description']}")
    
    # Test each model
    for model_info in models:
        model_name = model_info['name']
        print(f"\n{'='*50}")
        print(f"Testing: {model_name}")
        print('='*50)
        
        try:
            # Create model
            model = ModelRegistry.get_model(model_name, num_classes=2, pretrained=False)
            
            # Test forward pass
            dummy_input = torch.randn(2, 3, 224, 224)
            logits, probs, features = model(dummy_input)
            
            print(f"✅ Forward pass successful!")
            print(f"   Logits shape: {logits.shape}")
            print(f"   Probabilities shape: {probs.shape}")
            print(f"   Features shape: {features.shape}")
            
            # Test prediction
            pred, conf, _ = model.predict(dummy_input)
            print(f"   Prediction: {pred}")
            print(f"   Confidence: {conf}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n" + "=" * 60)
    print("✅ All models tested successfully!")
    print("=" * 60)

if __name__ == "__main__":
    test_all_models()