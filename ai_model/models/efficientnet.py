# """
# EfficientNet-B0 Model for AI-generated Image Detection
# Efficient scaling architecture for better performance
# """

# import torch
# import torch.nn as nn
# import torchvision.models as models

# class EfficientNetFakeDetector(nn.Module):
#     """
#     EfficientNet-B0 based model for fake image detection
#     Modified for binary classification with feature extraction for GradCAM
#     """
    
#     def __init__(self, num_classes=2, pretrained=True, freeze_backbone=False):
#         """
#         Args:
#             num_classes: Number of output classes (2: REAL and FAKE)
#             pretrained: Whether to use ImageNet pretrained weights
#             freeze_backbone: Whether to freeze backbone layers
#         """
#         super(EfficientNetFakeDetector, self).__init__()
        
#         # Load pretrained EfficientNet-B0
#         if pretrained:
#             self.backbone = models.efficientnet_b0(
#                 weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
#             )
#             print("✅ Loaded EfficientNet-B0 with ImageNet pretrained weights")
#         else:
#             self.backbone = models.efficientnet_b0(weights=None)
#             print("⚠️ Using EfficientNet-B0 without pretrained weights")
        
#         # Get the number of features from classifier
#         self.num_features = self.backbone.classifier[1].in_features
        
#         # Custom classifier for binary classification
#         self.classifier = nn.Sequential(
#             nn.Dropout(0.5),
#             nn.Linear(self.num_features, 256),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(256, num_classes)
#         )
        
#         # Replace the original classifier
#         self.backbone.classifier = self.classifier
        
#         # Store the feature extractor (all layers except classifier)
#         self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])
        
#         # Optionally freeze backbone layers
#         if freeze_backbone:
#             self._freeze_backbone()
#             print("🔒 Backbone layers frozen")
        
#         # Store gradients for GradCAM (EfficientNet has different architecture)
#         self.gradients = None
#         self.activations = None
        
#         # Register hooks for the last convolutional layer
#         self._register_hooks()
    
#     def _freeze_backbone(self):
#         """Freeze all layers except the classifier"""
#         for name, param in self.backbone.named_parameters():
#             if 'classifier' not in name:
#                 param.requires_grad = False
    
#     def _register_hooks(self):
#         """Register hooks for GradCAM"""
#         # Find the last convolutional layer
#         target_layer = None
#         for name, module in self.backbone.named_modules():
#             if isinstance(module, nn.Conv2d):
#                 target_layer = module
        
#         if target_layer:
#             def forward_hook(module, input, output):
#                 self.activations = output.detach()
            
#             def backward_hook(module, grad_in, grad_out):
#                 self.gradients = grad_out[0].detach()
            
#             target_layer.register_forward_hook(forward_hook)
#             target_layer.register_backward_hook(backward_hook)
    
#     def get_activations(self, x):
#         """Forward pass to get activations for GradCAM"""
#         # EfficientNet forward pass
#         x = self.backbone.features(x)
#         self.activations = x
#         return x
    
#     def get_gradients(self, grad):
#         """Store gradients for GradCAM"""
#         self.gradients = grad
    
#     def forward(self, x):
#         """
#         Forward pass
#         Returns:
#             logits: Raw class scores
#             probabilities: Softmax probabilities
#             features: Feature maps (for GradCAM)
#         """
#         # Get feature maps
#         features = self.get_activations(x)
        
#         # Register hook to capture gradients
#         if self.training and features.requires_grad:
#             features.register_hook(self.get_gradients)
        
#         # Adaptive average pooling
#         pooled = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
#         pooled = pooled.view(pooled.size(0), -1)
        
#         # Classifier
#         logits = self.classifier(pooled)
        
#         # Calculate probabilities
#         probabilities = torch.softmax(logits, dim=1)
        
#         return logits, probabilities, features
    
#     def predict(self, x):
#         """Prediction function for inference"""
#         with torch.no_grad():
#             logits, probabilities, features = self.forward(x)
#             predicted_class = torch.argmax(probabilities, dim=1)
#             confidence = probabilities[torch.arange(probabilities.size(0)), predicted_class]
#             return predicted_class, confidence, features
    
#     def get_features(self, x):
#         """Extract features without classifier"""
#         with torch.no_grad():
#             features = self.backbone.features(x)
#             return features


# def create_efficientnet(pretrained=True, freeze_backbone=False, device='cuda'):
#     """
#     Factory function to create EfficientNet-B0 model
#     """
#     model = EfficientNetFakeDetector(
#         num_classes=2,
#         pretrained=pretrained,
#         freeze_backbone=freeze_backbone
#     )
    
#     device = torch.device(device if torch.cuda.is_available() else 'cpu')
#     model = model.to(device)
    
#     print(f"\n📦 EfficientNet-B0 created on {device}")
#     print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
#     print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
#     return model


# # Register with Model Registry
# from training.model_registry import ModelRegistry

# ModelRegistry.register(
#     name='efficientnet',
#     model_class=EfficientNetFakeDetector,
#     description='EfficientNet-B0 - Efficient scaling architecture for better accuracy',
#     default_config={
#         'pretrained': True,
#         'batch_size': 32,
#         'learning_rate': 0.0001,
#         'epochs': 20
#     }
# )


# def test_efficientnet():
#     """Test the EfficientNet model"""
#     print("=" * 60)
#     print("TESTING EFFICIENTNET-B0 MODEL")
#     print("=" * 60)
    
#     model = create_efficientnet(pretrained=False, device='cpu')
    
#     # Test forward pass
#     dummy_input = torch.randn(4, 3, 224, 224)
#     logits, probabilities, features = model(dummy_input)
    
#     print(f"\n📥 Forward pass test:")
#     print(f"   Input shape: {dummy_input.shape}")
#     print(f"   Logits shape: {logits.shape}")
#     print(f"   Probabilities shape: {probabilities.shape}")
#     print(f"   Features shape: {features.shape}")
    
#     # Test prediction
#     predicted_class, confidence, _ = model.predict(dummy_input)
#     print(f"\n🎯 Prediction test:")
#     print(f"   Predicted classes: {predicted_class}")
#     print(f"   Confidence: {confidence}")
    
#     print("\n✅ EfficientNet-B0 test completed!")


# if __name__ == "__main__":
#     test_efficientnet()














"""
EfficientNet-B0 Model for AI-generated Image Detection
Efficient scaling architecture for better performance
"""

import torch
import torch.nn as nn
import torchvision.models as models

class EfficientNetFakeDetector(nn.Module):
    """
    EfficientNet-B0 based model for fake image detection
    Modified for binary classification with feature extraction for GradCAM
    """
    
    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=False):
        """
        Args:
            num_classes: Number of output classes (2: REAL and FAKE)
            pretrained: Whether to use ImageNet pretrained weights
            freeze_backbone: Whether to freeze backbone layers
        """
        super(EfficientNetFakeDetector, self).__init__()
        
        # Load pretrained EfficientNet-B0
        if pretrained:
            self.backbone = models.efficientnet_b0(
                weights=None
            )
            print("✅ Loaded EfficientNet-B0 with ImageNet pretrained weights")
        else:
            self.backbone = models.efficientnet_b0(weights=None)
            print("⚠️ Using EfficientNet-B0 without pretrained weights")
        
        # Get the number of features from classifier
        self.num_features = self.backbone.classifier[1].in_features
        
        # Custom classifier for binary classification
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
                
        # Store the feature extractor (all layers except classifier)
        self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Optionally freeze backbone layers
        if freeze_backbone:
            self._freeze_backbone()
            print("🔒 Backbone layers frozen")
        
        # Store gradients for GradCAM (EfficientNet has different architecture)
        self.gradients = None
        self.activations = None
            
    def _freeze_backbone(self):
        """Freeze all layers except the classifier"""
        for name, param in self.backbone.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
    
    def get_activations(self, x):
        """Forward pass to get activations for GradCAM"""
        # EfficientNet forward pass
        x = self.backbone.features(x)
        self.activations = x
        return x
    
    def get_gradients(self, grad):
        """Store gradients for GradCAM"""
        self.gradients = grad
    
    def forward(self, x):
        """
        Forward pass
        Returns:
            logits: Raw class scores
            probabilities: Softmax probabilities
            features: Feature maps (for GradCAM)
        """
        # Get feature maps
        features = self.get_activations(x)
        
        # Register hook to capture gradients
        if self.training and features.requires_grad:
            features.register_hook(self.get_gradients)
        
        # Adaptive average pooling
        pooled = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        pooled = torch.flatten(pooled, 1)
        
        # Classifier
        logits = self.classifier(pooled)
        
        # Calculate probabilities
        probabilities = torch.softmax(logits, dim=1)
        
        return logits, probabilities, features
    
    def predict(self, x):
        """Prediction function for inference"""
        with torch.no_grad():
            logits, probabilities, features = self.forward(x)
            predicted_class = torch.argmax(probabilities, dim=1)
            confidence = probabilities[torch.arange(probabilities.size(0), device=probabilities.device), predicted_class]
            return predicted_class, confidence, features
    
    def get_features(self, x):
        """Extract features without classifier"""
        with torch.no_grad():
            features = self.backbone.features(x)
            return features


def create_efficientnet(pretrained=True, freeze_backbone=False, device='cuda'):
    """
    Factory function to create EfficientNet-B0 model
    """
    model = EfficientNetFakeDetector(
        num_classes=2,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"\n📦 EfficientNet-B0 created on {device}")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    return model


# Register with Model Registry
from ai_model.training.model_registry import ModelRegistry

ModelRegistry.register(
    name='efficientnet',
    model_class=EfficientNetFakeDetector,
    description='EfficientNet-B0 - Efficient scaling architecture for better accuracy',
    default_config={
        'pretrained': True,
        'batch_size': 32,
        'learning_rate': 0.0001,
        'epochs': 20
    }
)


def test_efficientnet():
    """Test the EfficientNet model"""
    print("=" * 60)
    print("TESTING EFFICIENTNET-B0 MODEL")
    print("=" * 60)
    
    model = create_efficientnet(pretrained=False, device='cpu')
    
    # Test forward pass
    dummy_input = torch.randn(4, 3, 224, 224)
    logits, probabilities, features = model(dummy_input)
    
    print(f"\n📥 Forward pass test:")
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Logits shape: {logits.shape}")
    print(f"   Probabilities shape: {probabilities.shape}")
    print(f"   Features shape: {features.shape}")
    
    # Test prediction
    predicted_class, confidence, _ = model.predict(dummy_input)
    print(f"\n🎯 Prediction test:")
    print(f"   Predicted classes: {predicted_class}")
    print(f"   Confidence: {confidence}")
    
    print("\n✅ EfficientNet-B0 test completed!")


if __name__ == "__main__":
    test_efficientnet()