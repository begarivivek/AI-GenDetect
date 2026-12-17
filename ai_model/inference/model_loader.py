"""
Model loader for inference - Loads trained model for predictions
"""

import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.resnet50 import ResNet50FakeDetector

class ModelLoader:
    """Handles loading and managing the trained model"""
    
    def __init__(self, model_path, device=None):
        """
        Args:
            model_path: Path to the trained model .pth file
            device: 'cuda' or 'cpu' (auto-detects if None)
        """
        self.model_path = model_path
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        
    def load_model(self):
        """Load the trained model from checkpoint"""
        print(f"📥 Loading model from: {self.model_path}")
        print(f"💻 Using device: {self.device}")
        
        # Check if file exists
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at: {self.model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Create model instance
        self.model = ResNet50FakeDetector(num_classes=2, pretrained=False)
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("✅ Loaded model from training checkpoint")
            
            # Print checkpoint info if available
            if 'epoch' in checkpoint:
                print(f"   Epoch: {checkpoint['epoch']}")
            if 'history' in checkpoint and 'val_acc' in checkpoint['history']:
                best_acc = max(checkpoint['history']['val_acc'])
                print(f"   Best validation accuracy: {best_acc:.2f}%")
        else:
            # Direct state dict
            self.model.load_state_dict(checkpoint)
            print("✅ Loaded model state dict")
        
        # Move to device and set to eval mode
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print("✅ Model ready for inference!")
        return self.model
    
    def get_model(self):
        """Get the loaded model (loads if not already loaded)"""
        if self.model is None:
            self.load_model()
        return self.model


# Quick test
if __name__ == "__main__":
    # Test the loader
    model_path = "ai_model/checkpoints/best_model.pth"
    
    if os.path.exists(model_path):
        loader = ModelLoader(model_path)
        model = loader.load_model()
        
        # Test with dummy input
        dummy_input = torch.randn(1, 3, 224, 224).to(loader.device)
        with torch.no_grad():
            logits, probs, features = model(dummy_input)
            pred = torch.argmax(probs, dim=1)
            conf = probs[0, pred[0]]
        
        print(f"\n📊 Test inference:")
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Prediction: {'FAKE' if pred[0]==1 else 'REAL'}")
        print(f"   Confidence: {conf:.4f}")
    else:
        print(f"⚠️  Model not found at: {model_path}")