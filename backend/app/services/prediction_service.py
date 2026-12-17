"""
Prediction Service - Complete prediction service with model switching
"""

import sys
import os
import time
import io
import torch
from PIL import Image
import numpy as np
import json

# Add project root to path
sys.path.append('C:/Projects/detection-explainable-identification')

from ai_model.inference.predictor import Predictor
from ai_model.training.model_registry import ModelRegistry
from backend.app.utils.image_processing import ImageProcessor
from backend.app.services.explainability_service import ExplainabilityService


class PredictionService:
    """Complete prediction service with model switching and explainability"""
    
    def __init__(self, model_path=None):
        """
        Initialize with trained model
        
        Args:
            model_path: Path to trained model (legacy, now uses registry)
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.active_model_name = None
        self.active_model_accuracy = 0
        self.model = None
        self.predictor = None
        self.explainer = None
        self.processor = ImageProcessor()
        
        # Load performance data
        self.performance_data = self._load_performance_data()
        
        # Load default model
        self._load_default_model()
        
        print("✅ Prediction Service initialized with model switching support")
    
    def _load_performance_data(self):
        """Load model performance comparison data"""
        BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        comparison_path = os.path.join(
            BASE_DIR,
            "ai_model",
            "checkpoints",
            "model_comparison.json"
        )
        if os.path.exists(comparison_path):
            with open(comparison_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _load_default_model(self):
        """Load the default model (EfficientNet)"""
        default_model = 'efficientnet'
        
        # Check if checkpoint exists
        checkpoint_path = ModelRegistry.get_checkpoint_path(default_model)
        
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            print(f"⚠️ Default model {default_model} not found, trying ResNet50...")
            default_model = 'resnet50'
            checkpoint_path = ModelRegistry.get_checkpoint_path(default_model)
        
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            print(f"⚠️ ResNet50 not found, trying Baseline CNN...")
            default_model = 'baseline_cnn'
            checkpoint_path = ModelRegistry.get_checkpoint_path(default_model)
        
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise FileNotFoundError("No trained models found! Please download models from Colab.")
        
        # Load the model
        self._load_model(default_model, checkpoint_path)
    
    def _load_model(self, model_name: str, checkpoint_path: str):
        """Load a specific model"""
        print(f"🔄 Loading model: {model_name}")
        
        # Load model using registry
        self.model = ModelRegistry.load_model(
            name=model_name,
            checkpoint_path=checkpoint_path,
            device=self.device,
            num_classes=2
        )
        
        # Update predictor
        if self.predictor:
            self.predictor.model = self.model
        else:
            # Create predictor with the model
            self.predictor = Predictor(device=self.device)
            self.predictor.model = self.model
            if checkpoint_path is None:
                raise ValueError("Checkpoint path is None — cannot load model")
            self.predictor.model = self.model
            self.predictor.device = self.device
        
        # 🔥 ALWAYS recreate explainer (IMPORTANT)
        self.explainer = ExplainabilityService(
            model_name=model_name,
            model_path=checkpoint_path
        )
        
        self.active_model_name = model_name
        self.active_model_accuracy = self.performance_data.get(model_name, {}).get('best_accuracy', 0)
        
        print(f"✅ Loaded {model_name} (Accuracy: {self.active_model_accuracy:.2f}%)")
    
    def switch_model(self, model_name: str):
        """
        Switch to a different model
        
        Args:
            model_name: Name of model to switch to ('resnet50', 'efficientnet', 'baseline_cnn')
        
        Returns:
            dict: Result with new model info
        """
        if model_name == self.active_model_name:
            return {
                "message": f"Model '{model_name}' is already active",
                "active_model": model_name,
                "accuracy": self.active_model_accuracy
            }
        
        # Check if model exists in registry
        model_info = ModelRegistry.get_model_info(model_name)
        if not model_info:
            raise ValueError(f"Model '{model_name}' not found. Available: {[m['name'] for m in ModelRegistry.list_models()]}")
        
        # Get checkpoint path
        checkpoint_path = ModelRegistry.get_checkpoint_path(model_name)
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint for '{model_name}' not found at {checkpoint_path}")
        
        # Load the new model
        self._load_model(model_name, checkpoint_path)
        
        return {
            "message": f"Successfully switched to {model_name}",
            "active_model": self.active_model_name,
            "accuracy": self.active_model_accuracy
        }
    
    def get_available_models(self):
        """Get list of available models with their info"""
        models = ModelRegistry.list_models()
        result = []
        for model in models:
            result.append({
                "name": model['name'],
                "description": model['description'],
                "accuracy": self.performance_data.get(model['name'], {}).get('best_accuracy', 0),
                "checkpoint_exists": model.get('checkpoint_exists', False),
                "is_active": model['name'] == self.active_model_name
            })
        return result
    
    def get_active_model_info(self):
        """Get info about currently active model"""
        return {
            "name": self.active_model_name,
            "accuracy": self.active_model_accuracy
        }
    
    def predict_with_explanation(self, image_input, save_history=True):
        """
        Complete prediction with explanation
        
        Args:
            image_input: Can be base64 string, bytes, PIL Image, or file path
            save_history: Whether to save to database
        
        Returns:
            dict: Complete prediction result with explanation
        """
        start_time = time.time()
        
        # Process image
        if isinstance(image_input, str) and (image_input.startswith('data:image') or 
                                            len(image_input) > 100):  # Base64
            image = self.processor.decode_base64(image_input)
            source = "base64_upload"
        elif isinstance(image_input, str) and os.path.exists(image_input):  # File path
            image = Image.open(image_input).convert('RGB')
            source = image_input
        elif isinstance(image_input, bytes):  # Bytes
            image = Image.open(io.BytesIO(image_input)).convert('RGB')
            source = "bytes_upload"
        elif isinstance(image_input, Image.Image):  # PIL Image
            image = image_input
            source = "pil_image"
        else:
            raise ValueError("Unsupported image input type")
        
        # Get prediction
        prediction = self.predictor.predict_from_image(image, source)
        
        # Generate explanation
        explanation = self.explainer.generate_explanation(image, prediction)
        
        # Save uploaded image
        image_path = self.processor.save_upload(image)
        
        # Compile result
        total_time = (time.time() - start_time) * 1000
        
        result = {
            'prediction': prediction['prediction'],
            'confidence': prediction['confidence'],
            'class_probabilities': prediction['class_probabilities'],
            'heatmap_path': explanation['heatmap_path'],
            "overlay_path": explanation.get("overlay_path"),
            'image_path': image_path,
            'processing_time_ms': {
                'total': total_time,
                'prediction': prediction['processing_time_ms'],
                'explanation': total_time - prediction['processing_time_ms']
            },
            'model_version': f"{self.active_model_name}_v1",
            'model_accuracy': self.active_model_accuracy,
            'explained_class': explanation['explained_class']
        }
        
        return result
    
    def predict_batch(self, images, generate_explanations=True):
        """
        Predict on multiple images
        
        Args:
            images: List of images (various formats)
            generate_explanations: Whether to generate heatmaps
        
        Returns:
            List of results
        """
        pil_images = []
        for img in images:
            if isinstance(img, str) and os.path.exists(img):
                pil_images.append(Image.open(img).convert('RGB'))
            elif isinstance(img, Image.Image):
                pil_images.append(img)
            else:
                raise ValueError(f"Unsupported image type: {type(img)}")
        
        predictions = self.predictor.predict_batch(pil_images)
        
        if generate_explanations:
            explanations = self.explainer.generate_explanation_batch(pil_images, predictions)
            results = []
            for pred, exp in zip(predictions, explanations):
                results.append({
                    **pred,
                    'heatmap_path': exp['heatmap_path'],
                    'explained_class': exp['explained_class'],
                    'model_version': f"{self.active_model_name}_v1",
                    'model_accuracy': self.active_model_accuracy
                })
            return results
        else:
            return predictions

# 🔥 SINGLETON INSTANCE (IMPORTANT)
_prediction_service_instance = None

def get_prediction_service():
    global _prediction_service_instance
    if _prediction_service_instance is None:
        _prediction_service_instance = PredictionService()
    return _prediction_service_instance