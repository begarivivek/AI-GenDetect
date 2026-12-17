"""
Model Registry - Manages available models and their metadata
"""

import os
import torch
import torch.nn as nn
from typing import Dict, Any, Optional

class ModelRegistry:
    """
    Registry for all available models
    Handles loading, saving, and model information
    """
    
    # Registry of available models
    _models = {}
    
    @classmethod
    def register(cls, name: str, model_class, description: str = "", 
                default_config: Dict = None):

        # 🔥 IMPORTANT: Prevent overwriting existing model
        if name in cls._models:
            print(f"⚠️ Model {name} already registered, skipping overwrite")
            return

        cls._models[name] = {
            'class': model_class,
            'description': description,
            'default_config': default_config or {},
            'checkpoint_path': None
        }
        print(f"✅ Registered model: {name}")
        
    @classmethod
    def get_model(cls, name: str, **kwargs):
        """
        Get model instance by name
        
        Args:
            name: Model identifier
            **kwargs: Additional arguments to pass to model constructor
        """
        if name not in cls._models:
            raise ValueError(f"Model '{name}' not found. Available: {list(cls._models.keys())}")
        
        model_class = cls._models[name]['class']
        return model_class(**kwargs)
    
    @classmethod
    def list_models(cls) -> list:
        """List all registered models with their info"""
        result = []

        for name, info in cls._models.items():
            path = info.get('checkpoint_path')

            result.append({
                'name': name,
                'description': info['description'],
                'has_pretrained': 'pretrained' in info.get('default_config', {}),
                'checkpoint': path,
                'checkpoint_exists': os.path.exists(path) if path else False
            })

        return result
    @classmethod
    def get_model_info(cls, name: str) -> Optional[Dict]:
        """Get information about a specific model"""
        if name not in cls._models:
            return None
        return {
            'name': name,
            'description': cls._models[name]['description'],
            'default_config': cls._models[name]['default_config'],
            'checkpoint_path': cls._models[name].get('checkpoint_path')
        }
    
    @classmethod
    def set_checkpoint_path(cls, name: str, path: str):
        """Set checkpoint path for a model"""
        if name in cls._models:
            cls._models[name]['checkpoint_path'] = path
            print(f"📁 Checkpoint path set for {name}: {path}")
    
    @classmethod
    def register_checkpoint(cls, name: str, checkpoint_path: str):
        """
        Register checkpoint path for a model (wrapper for set_checkpoint_path)
        
        Args:
            name: Model identifier
            checkpoint_path: Path to the best_model.pth file
        """
        if name in cls._models:
            cls._models[name]['checkpoint_path'] = checkpoint_path
            if os.path.exists(checkpoint_path):
                print(f"✅ Registered checkpoint for {name}: {checkpoint_path}")
            else:
                print(f"⚠️ Checkpoint file not found for {name}: {checkpoint_path}")
        else:
            print(f"⚠️ Model {name} not found in registry")
    
    @classmethod
    def get_checkpoint_path(cls, name: str) -> Optional[str]:
        """Get checkpoint path for a model"""
        if name in cls._models:
            return cls._models[name].get('checkpoint_path')
        return None
    
    @classmethod
    def load_model(cls, name: str, checkpoint_path: str = None, 
                   device: str = 'cuda', num_classes: int = 2):
        """
        Load a model with weights
        
        Args:
            name: Model identifier
            checkpoint_path: Path to checkpoint (uses registered if None)
            device: Device to load model on
            num_classes: Number of output classes
        """
        print(f"🚀 Loading model from registry: {name}")
        
        # Get model class
        if name not in cls._models:
            raise ValueError(f"Model '{name}' not found. Available: {list(cls._models.keys())}")
        
        model_class = cls._models[name]['class']
        
        # Create model instance
        # Check if model expects 'pretrained' parameter
        import inspect
        if 'pretrained' in inspect.signature(model_class.__init__).parameters:
            model = model_class(num_classes=num_classes, pretrained=True)
        else:
            model = model_class(num_classes=num_classes)
        
        # Determine checkpoint path
        if checkpoint_path is None:
            checkpoint_path = cls._models[name].get('checkpoint_path')
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Loaded {name} from {checkpoint_path} (epoch {checkpoint.get('epoch', 'unknown')})")
            else:
                model.load_state_dict(checkpoint)
                print(f"✅ Loaded {name} from {checkpoint_path}")
        else:
            print(f"⚠️ No checkpoint found for {name}, using fresh model")
        
        model = model.to(device)
        model.eval()
        
        return model
    
    @classmethod
    def compare_models(cls, results: Dict[str, Dict]) -> Dict:
        """
        Compare performance across models
        
        Args:
            results: Dictionary mapping model names to their metrics
        
        Returns:
            Comparison dictionary with rankings
        """
        if not results:
            return {}
        
        # Find best model for each metric
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        best_models = {}
        
        for metric in metrics:
            best_value = -1
            best_model = None
            for model_name, metrics_dict in results.items():
                value = metrics_dict.get(metric, 0)
                if value > best_value:
                    best_value = value
                    best_model = model_name
            best_models[metric] = {'model': best_model, 'value': best_value}
        
        # Calculate improvement over baseline
        baseline = results.get('baseline_cnn', {})
        improvements = {}
        for model_name, metrics_dict in results.items():
            if model_name != 'baseline_cnn':
                improvements[model_name] = {
                    metric: metrics_dict.get(metric, 0) - baseline.get(metric, 0)
                    for metric in metrics
                }
        
        return {
            'best_models': best_models,
            'improvements': improvements,
            'rankings': {
                metric: sorted(
                    [(name, data.get(metric, 0)) for name, data in results.items()],
                    key=lambda x: x[1],
                    reverse=True
                )
                for metric in metrics
            }
        }


# We'll register models after they're defined
# This will be populated in the model files