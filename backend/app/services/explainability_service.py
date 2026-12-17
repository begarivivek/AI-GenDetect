"""
Explainability Service - Handles GradCAM generation for API
"""

import sys
import os
import torch
from PIL import Image
import uuid
from datetime import datetime

# Add project root to path
sys.path.append('C:/Projects/detection-explainable-identification')

from ai_model.explainability.gradcam import GradCAM
from ai_model.training.model_registry import ModelRegistry
from ai_model.utils.transforms import get_inference_transform

class ExplainabilityService:
    """Service for generating explanations"""
    
    def __init__(self, model_name, model_path):
        """
        Initialize with trained model
        
        Args:
            model_path: Path to trained model
        """
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = ModelRegistry.load_model(
            name=model_name,
            checkpoint_path=model_path,
            device=self.device,
            num_classes=2
        )
        self.model.eval()
        
        # Initialize GradCAM
        self.gradcam = GradCAM(self.model)
        
        # Transform
        self.transform = get_inference_transform()
        
        # Storage path for heatmaps
        self.heatmap_dir = "storage/heatmaps"
        self.overlay_dir = "storage/overlays"

        os.makedirs(self.heatmap_dir, exist_ok=True)
        os.makedirs(self.overlay_dir, exist_ok=True)
        
        print(f"✅ Explainability Service initialized on {self.device}")
    
    def generate_explanation(self, image, prediction_result=None):
        """
        Generate GradCAM explanation for image
        """
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        if prediction_result and 'prediction_code' in prediction_result:
            target_class = prediction_result['prediction_code']
        else:
            self.model.zero_grad()
            logits, probs, _ = self.model(input_tensor)
            target_class = torch.argmax(probs, dim=1).item()
            loss = logits[:, target_class]
            loss.backward()

        heatmap, result = self.gradcam.generate_heatmap(input_tensor, target_class)

        unique_id = uuid.uuid4().hex[:8]

        # RAW heatmap
        heatmap_filename = f"heatmap_{unique_id}.png"
        heatmap_path = os.path.join(self.heatmap_dir, heatmap_filename)
        self.gradcam.save_raw_heatmap(heatmap, heatmap_path)

        # OVERLAY
        overlay_filename = f"overlay_{unique_id}.png"
        overlay_path = os.path.join(self.overlay_dir, overlay_filename)
        self.gradcam.save_overlay(image, heatmap, overlay_path, alpha=0.5)

        return {
            'heatmap_path': f"storage/heatmaps/{heatmap_filename}",
            'overlay_path': f"storage/overlays/{overlay_filename}",
            'heatmap_data': heatmap.tolist(),
            'explained_class': 'FAKE' if target_class == 1 else 'REAL',
            'explanation_result': result
        }
    
    def generate_explanation_batch(self, images, predictions=None):
        """
        Generate explanations for multiple images
        
        Args:
            images: List of PIL Images
            predictions: Optional list of prediction results
        
        Returns:
            List of explanation results
        """
        results = []
        for i, image in enumerate(images):
            pred = predictions[i] if predictions else None
            result = self.generate_explanation(image, pred)
            results.append(result)
        
        return results


# Test function
def test_explainability():
    """Test the explainability service"""
    
    from PIL import Image
    import numpy as np
    
    print("=" * 60)
    print("TESTING EXPLAINABILITY SERVICE")
    print("=" * 60)
    
    # Initialize service
    model_path = "ai_model/checkpoints/best_model.pth"
    service = ExplainabilityService(model_path)
    
    # Create test image
    test_image = Image.fromarray(
        (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
    )
    
    # Generate explanation
    print("\n🎨 Generating explanation...")
    result = service.generate_explanation(test_image)
    
    print(f"\n📊 Results:")
    print(f"   Heatmap path: {result['heatmap_path']}")
    print(f"   Explained class: {result['explained_class']}")
    print(f"   Confidence: {result['explanation_result']['confidence']:.4f}")
    
    # Check if file was created
    if os.path.exists(result['heatmap_path']):
        print(f"✅ Heatmap saved successfully!")
        print(f"   File size: {os.path.getsize(result['heatmap_path'])} bytes")
    else:
        print(f"❌ Heatmap file not found!")
    
    print("\n✅ Explainability service test completed!")


if __name__ == "__main__":
    test_explainability()