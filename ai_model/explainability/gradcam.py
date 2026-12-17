"""
GradCAM Explainability Module
Generates heatmaps to show what regions the model focuses on
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import os
from datetime import datetime

class GradCAM:
    """
    GradCAM implementation for model explainability
    """
    
    def __init__(self, model, target_layer=None):
        """
        Args:
            model: The PyTorch model
            target_layer: Which layer to visualize (default: last conv layer)
        """
        self.model = model
        self.model.eval()
        
        # Store gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()

    def _get_target_layer(self):
        # ResNet
        if hasattr(self.model, "layer4"):
            return self.model.layer4[-1]

        # EfficientNet
        if hasattr(self.model, "backbone"):
            return self.model.backbone.features[-1]

        # Fallback
        for module in reversed(list(self.model.modules())):
            if isinstance(module, torch.nn.Conv2d):
                return module

        raise ValueError("No Conv2d layer found in model")

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        target_layer = self._get_target_layer()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

        print(f"✅ GradCAM hooked to: {target_layer}")
    
    def generate_heatmap(self, input_tensor, target_class=None):
        """
        Generate GradCAM heatmap
        
        Args:
            input_tensor: Preprocessed input image (1, C, H, W)
            target_class: Which class to explain (None = predicted class)
        
        Returns:
            heatmap: Numpy array of heatmap
            result: Prediction result
        """
        # Forward pass
        logits, probabilities, _ = self.model(input_tensor)
        
        # Get prediction
        if target_class is None:
            target_class = torch.argmax(probabilities, dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1
        logits.backward(gradient=one_hot, retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients
        activations = self.activations
        
        if gradients is None or activations is None:
            raise ValueError("No gradients/activations captured. Check hooks.")
        
        # Global average pooling of gradients
        pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
        
        # Weight activations by pooled gradients
        for i in range(activations.shape[1]):
            activations[:, i, :, :] *= pooled_gradients[i]
        
        # Average across channels
        heatmap = torch.mean(activations, dim=1).squeeze().cpu().detach().numpy()
        
        # ReLU and normalize
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap = heatmap / np.max(heatmap)
        
        return heatmap, {
            'prediction': 'FAKE' if target_class == 1 else 'REAL',
            'confidence': probabilities[0, target_class].item(),
            'class_probabilities': {
                'REAL': probabilities[0, 0].item(),
                'FAKE': probabilities[0, 1].item()
            }
        }
    
    def overlay_heatmap(self, image, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """
        Overlay heatmap on original image
        
        Args:
            image: Original PIL Image or numpy array
            heatmap: GradCAM heatmap
            alpha: Transparency of heatmap
            colormap: OpenCV colormap
        
        Returns:
            overlaid: Image with heatmap overlay
        """
        # Convert PIL to numpy if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Resize heatmap to match image size
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        
        # Convert image to RGB if grayscale
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        # Overlay
        overlaid = cv2.addWeighted(image, 1-alpha, heatmap, alpha, 0)
        
        return overlaid
    
    def save_heatmap(self, image, heatmap, save_path):
        """
        Save heatmap overlay to file
        
        Args:
            image: Original image
            heatmap: GradCAM heatmap
            save_path: Path to save the visualization
        """
        overlaid = self.overlay_heatmap(image, heatmap)
        
        # Convert BGR to RGB for saving
        overlaid_rgb = cv2.cvtColor(overlaid, cv2.COLOR_BGR2RGB)
        
        # Save
        Image.fromarray(overlaid_rgb).save(save_path)
        return save_path

    def save_raw_heatmap(self, heatmap, save_path):
        """
        Save raw GradCAM heatmap (colored, no overlay)
        """
        h, w = heatmap.shape
        heatmap_resized = cv2.resize(heatmap, (w * 4, h * 4))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        Image.fromarray(heatmap_rgb).save(save_path)
        return save_path


    def save_overlay(self, image, heatmap, save_path, alpha=0.5):
        """
        Save heatmap overlay on original image
        """
        overlaid = self.overlay_heatmap(image, heatmap, alpha=alpha)
        overlaid_rgb = cv2.cvtColor(overlaid, cv2.COLOR_BGR2RGB)
        Image.fromarray(overlaid_rgb).save(save_path)
        return save_path

# Test function
def test_gradcam():
    """Test GradCAM with dummy input"""
    
    import sys
    sys.path.append('C:/Projects/detection-explainable-identification')
    
    from ai_model.inference.model_loader import ModelLoader
    from ai_model.utils.transforms import get_inference_transform
    from PIL import Image
    import numpy as np
    
    print("=" * 60)
    print("TESTING GRADCAM")
    print("=" * 60)
    
    # Load model
    model_path = "ai_model/checkpoints/best_model.pth"
    loader = ModelLoader(model_path)
    model = loader.load_model()
    
    # Create GradCAM
    gradcam = GradCAM(model)
    
    # Create dummy image
    dummy_image = Image.fromarray(
        (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
    )
    
    # Transform
    transform = get_inference_transform()
    input_tensor = transform(dummy_image).unsqueeze(0)
    
    # Generate heatmap
    heatmap, result = gradcam.generate_heatmap(input_tensor)
    
    print(f"\n📊 Prediction: {result['prediction']}")
    print(f"   Confidence: {result['confidence']:.4f}")
    print(f"   Heatmap shape: {heatmap.shape}")
    print(f"   Heatmap range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
    
    # Overlay test
    overlaid = gradcam.overlay_heatmap(dummy_image, heatmap)
    print(f"\n🎨 Overlay shape: {overlaid.shape}")
    
    print("\n✅ GradCAM test completed!")


if __name__ == "__main__":
    test_gradcam()