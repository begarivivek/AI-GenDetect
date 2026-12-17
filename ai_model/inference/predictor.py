"""
Prediction engine - Core prediction logic
"""

import torch
import numpy as np
from PIL import Image
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.model_loader import ModelLoader
from utils.transforms import get_inference_transform

class Predictor:
    """Main prediction class"""
    
    def __init__(self, model_path=None, device=None):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to trained model
            device: 'cuda' or 'cpu'
        """
        self.model_path = model_path
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = None
        
        # Image transform for inference
        self.transform = get_inference_transform()
        
        # Class mapping
        self.class_names = ['REAL', 'FAKE']
        
        print(f"\n🎯 Predictor initialized on {self.device}")
    
    def predict_from_path(self, image_path):
        """
        Predict from image file path
        
        Args:
            image_path: Path to image file
            
        Returns:
            dict: Prediction results
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        return self.predict_from_image(image, image_path)
    
    def predict_from_image(self, image, source="unknown"):
        """
        Predict from PIL Image
        
        Args:
            image: PIL Image object
            source: Source identifier (path or 'upload')
            
        Returns:
            dict: Prediction results
        """
        start_time = time.time()
        
        # Preprocess
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            logits, probabilities, features = self.model(input_tensor)
            
            # Get prediction
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_class].item()
            
            # Get all class probabilities
            class_probs = {
                self.class_names[i]: probabilities[0, i].item()
                for i in range(len(self.class_names))
            }
        
        processing_time = (time.time() - start_time) * 1000  # ms
        
        # Prepare result
        result = {
            'prediction': self.class_names[predicted_class],
            'prediction_code': predicted_class,  # 0: REAL, 1: FAKE
            'confidence': confidence,
            'class_probabilities': class_probs,
            'processing_time_ms': processing_time,
            'source': source,
            'features': features  # Will be used for GradCAM
        }
        
        return result
    
    def predict_batch(self, images):
        """
        Predict on a batch of images
        
        Args:
            images: List of PIL Images
            
        Returns:
            List of prediction results
        """
        # Preprocess batch
        batch_tensor = []
        for img in images:
            tensor = self.transform(img)
            batch_tensor.append(tensor)
        
        batch_tensor = torch.stack(batch_tensor).to(self.device)
        
        # Inference
        with torch.no_grad():
            logits, probabilities, features = self.model(batch_tensor)
            predicted_classes = torch.argmax(probabilities, dim=1)
            confidences = probabilities[torch.arange(len(probabilities)), predicted_classes]
        
        # Prepare results
        results = []
        for i in range(len(images)):
            result = {
                'prediction': self.class_names[predicted_classes[i].item()],
                'prediction_code': predicted_classes[i].item(),
                'confidence': confidences[i].item(),
                'class_probabilities': {
                    self.class_names[j]: probabilities[i, j].item()
                    for j in range(len(self.class_names))
                },
                'features': features[i]  # Individual features for each image
            }
            results.append(result)
        
        return results


# Test function
def test_predictor():
    """Test the predictor with sample images"""
    
    print("=" * 60)
    print("TESTING PREDICTOR")
    print("=" * 60)
    
    # Create predictor
    model_path = "ai_model/checkpoints/best_model.pth"
    
    if not os.path.exists(model_path):
        print(f"⚠️  Model not found at: {model_path}")
        print("Please place your best_model.pth in ai_model/checkpoints/")
        return
    
    predictor = Predictor(model_path)
    
    # Test with random image (since we don't have sample images yet)
    print("\n📸 Testing with random tensor (simulated image)...")
    
    # Create random image tensor (simulating a real image)
    dummy_image = Image.fromarray(
        (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
    )
    
    # Predict
    result = predictor.predict_from_image(dummy_image, source="test")
    
    print("\n📊 Prediction Result:")
    print(f"   Prediction: {result['prediction']}")
    print(f"   Confidence: {result['confidence']:.4f}")
    print(f"   Processing time: {result['processing_time_ms']:.2f} ms")
    print(f"\n   Class probabilities:")
    for class_name, prob in result['class_probabilities'].items():
        print(f"     {class_name}: {prob:.4f}")
    
    print("\n✅ Predictor test completed!")
    return predictor


if __name__ == "__main__":
    predictor = test_predictor()