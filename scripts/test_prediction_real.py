"""
Test prediction system with real images from datasets
"""

import sys
import os
import random
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.inference.predictor import Predictor

def get_sample_images_from_datasets(num_samples=4):
    """
    Get real sample images from CIFAKE test set
    """
    samples = []
    
    # Paths to datasets
    cifake_test_fake = "datasets/cifake/test/FAKE"
    cifake_test_real = "datasets/cifake/test/REAL"
    
    # Get REAL images
    if os.path.exists(cifake_test_real):
        real_images = [os.path.join(cifake_test_real, f) 
                      for f in os.listdir(cifake_test_real)[:num_samples//2]
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for img_path in real_images:
            samples.append(('REAL (CIFAKE)', img_path, Image.open(img_path).convert('RGB')))
    
    # Get FAKE images
    if os.path.exists(cifake_test_fake):
        fake_images = [os.path.join(cifake_test_fake, f) 
                      for f in os.listdir(cifake_test_fake)[:num_samples//2]
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for img_path in fake_images:
            samples.append(('FAKE (CIFAKE)', img_path, Image.open(img_path).convert('RGB')))
    
    return samples

def display_prediction(image, result, title=""):
    """Display image with prediction"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Show image
    ax1.imshow(image)
    ax1.set_title(f"{title}\nTrue: {result['source']}")
    ax1.axis('off')
    
    # Show confidence bars
    classes = list(result['class_probabilities'].keys())
    probs = list(result['class_probabilities'].values())
    colors = ['green' if c == 'REAL' else 'red' for c in classes]
    
    bars = ax2.barh(classes, probs, color=colors)
    ax2.set_xlim(0, 1)
    ax2.set_title(f"Prediction: {result['prediction']}\nConfidence: {result['confidence']:.2%}")
    
    # Add value labels on bars
    for bar, prob in zip(bars, probs):
        ax2.text(prob + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{prob:.1%}', va='center')
    
    plt.tight_layout()
    plt.show()

def main():
    print("=" * 60)
    print("TESTING PREDICTION SYSTEM WITH REAL IMAGES")
    print("=" * 60)
    
    # Check if model exists
    model_path = "ai_model/checkpoints/best_model.pth"
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        return
    
    # Initialize predictor
    print("\n🚀 Initializing predictor...")
    predictor = Predictor(model_path)
    
    # Get real sample images
    print("\n📸 Loading real test images from CIFAKE...")
    samples = get_sample_images_from_datasets()
    
    if not samples:
        print("❌ No test images found!")
        return
    
    print(f"✅ Loaded {len(samples)} test images")
    
    # Test predictions
    print("\n" + "=" * 60)
    print("RUNNING PREDICTIONS ON REAL IMAGES")
    print("=" * 60)
    
    correct = 0
    for source_name, img_path, image in samples:
        print(f"\n🖼️  Testing: {os.path.basename(img_path)}")
        print(f"   True label: {source_name}")
        print("-" * 40)
        
        # Predict
        result = predictor.predict_from_image(image, source=source_name)
        
        # Display results
        true_is_fake = 'FAKE' in source_name
        pred_is_fake = result['prediction'] == 'FAKE'
        is_correct = (true_is_fake == pred_is_fake)
        
        if is_correct:
            correct += 1
            status = "✅ CORRECT"
        else:
            status = "❌ INCORRECT"
        
        print(f"   Prediction: {result['prediction']} {status}")
        print(f"   Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        print(f"   Time: {result['processing_time_ms']:.2f} ms")
        print(f"\n   Class probabilities:")
        for class_name, prob in result['class_probabilities'].items():
            bar_length = int(prob * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            print(f"     {class_name}: {prob:.4f} {bar}")
        
        # Show visualization (optional)
        # display_prediction(image, result, f"True: {source_name}")
    
    # Summary
    print("\n" + "=" * 60)
    print(f"SUMMARY: {correct}/{len(samples)} correct ({correct/len(samples)*100:.1f}%)")
    print("=" * 60)

if __name__ == "__main__":
    main()