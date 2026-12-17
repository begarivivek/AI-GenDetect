"""
Test the prediction system with sample images
"""

import sys
import os
from PIL import Image
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.inference.predictor import Predictor

def create_sample_images():
    """Create sample test images (REAL and FAKE simulations)"""
    samples = []
    
    # Create a "REAL" looking image (natural colors, patterns)
    real_img = np.zeros((224, 224, 3), dtype=np.uint8)
    real_img[:, :, 0] = 135  # R
    real_img[:, :, 1] = 206  # G
    real_img[:, :, 2] = 235  # B - sky blue
    # Add some gradient
    for i in range(224):
        real_img[i, :, :] = real_img[i, :, :] * (1 - i/448)
    samples.append(('REAL_simulation', Image.fromarray(real_img)))
    
    # Create a "FAKE" looking image (artifacts, unusual patterns)
    fake_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    # Add some structured noise
    for i in range(0, 224, 32):
        fake_img[i:i+16, :, :] = 255
    samples.append(('FAKE_simulation', Image.fromarray(fake_img)))
    
    return samples

def main():
    print("=" * 60)
    print("TESTING PREDICTION SYSTEM")
    print("=" * 60)
    
    # Check if model exists
    model_path = "ai_model/checkpoints/best_model.pth"
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please ensure best_model.pth is in the checkpoints folder")
        return
    
    # Initialize predictor
    print("\n🚀 Initializing predictor...")
    predictor = Predictor(model_path)
    
    # Create test images
    print("\n📸 Creating test images...")
    test_images = create_sample_images()
    
    # Test predictions
    print("\n" + "=" * 60)
    print("RUNNING PREDICTIONS")
    print("=" * 60)
    
    for name, image in test_images:
        print(f"\n🖼️  Testing: {name}")
        print("-" * 40)
        
        # Predict
        result = predictor.predict_from_image(image, source=name)
        
        # Display results
        print(f"   Prediction: {result['prediction']}")
        print(f"   Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        print(f"   Time: {result['processing_time_ms']:.2f} ms")
        print(f"\n   Class probabilities:")
        for class_name, prob in result['class_probabilities'].items():
            bar_length = int(prob * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            print(f"     {class_name}: {prob:.4f} {bar}")
    
    print("\n" + "=" * 60)
    print("✅ PREDICTION SYSTEM TEST COMPLETED")
    print("=" * 60)

if __name__ == "__main__":
    main()