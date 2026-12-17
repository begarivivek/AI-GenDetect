"""
Register trained models with their checkpoint paths
Run this after downloading models from Colab to local machine
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.training.model_registry import ModelRegistry
from ai_model.models import resnet50
from ai_model.models import efficientnet
from ai_model.models import baseline_cnn
import json

# Define checkpoint paths
checkpoints = {
    'baseline_cnn': 'ai_model/checkpoints/baseline_cnn/best_model.pth',
    'resnet50': 'ai_model/checkpoints/resnet50/best_model.pth',
    'efficientnet': 'ai_model/checkpoints/efficientnet/best_model.pth'
}

print("=" * 60)
print("📦 REGISTERING TRAINED MODELS")
print("=" * 60)

# First, ensure models are already registered (they should be from model files)
# List all currently registered models
registered = ModelRegistry.list_models()
print("\n📋 Currently registered models:")
for model in registered:
    print(f"   • {model['name']}")

# Register checkpoints
print("\n📁 Registering checkpoint paths...")
for model_name, checkpoint_path in checkpoints.items():
    if os.path.exists(checkpoint_path):
        ModelRegistry.register_checkpoint(model_name, checkpoint_path)
        # Get file size
        size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
        print(f"   ✅ {model_name}: {size_mb:.1f} MB")
    else:
        print(f"   ❌ {model_name}: Not found at {checkpoint_path}")
        print(f"      Please download from Colab and place at this location")

# Load and display comparison results
comparison_path = 'ai_model/checkpoints/model_comparison.json'
if os.path.exists(comparison_path):
    with open(comparison_path, 'r') as f:
        comparison = json.load(f)
    
    print("\n" + "=" * 60)
    print("📊 MODEL PERFORMANCE COMPARISON")
    print("=" * 60)
    for model_name, data in comparison.items():
        accuracy = data.get('best_accuracy', 0)
        print(f"   {model_name:<15}: {accuracy:.2f}%")
    
    # Find best model
    best = max(comparison.items(), key=lambda x: x[1].get('best_accuracy', 0))
    print(f"\n🏆 BEST MODEL: {best[0]} with {best[1]['best_accuracy']:.2f}%")
else:
    print("\n⚠️ model_comparison.json not found at:", comparison_path)

print("\n" + "=" * 60)
print("✅ Model registration complete!")
print("=" * 60)

# Final verification
print("\n📋 Final registered models with checkpoints:")
for model in ModelRegistry.list_models():
    status = "✅" if model['checkpoint_exists'] else "❌"
    print(f"   {status} {model['name']}: {model['checkpoint']}")