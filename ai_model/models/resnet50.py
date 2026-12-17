# """
# ResNet50 Model for AI-generated Image Detection
# Modified for binary classification with feature extraction for GradCAM
# """

# import torch
# import torch.nn as nn
# import torchvision.models as models

# class ResNet50FakeDetector(nn.Module):

#     def __init__(self, num_classes=2, pretrained=True, freeze_backbone=False):

#         super().__init__()

#         if pretrained:
#             weights = models.ResNet50_Weights.IMAGENET1K_V1
#             backbone = models.resnet50(weights=weights)
#             print("✅ Loaded pretrained ResNet50")
#         else:
#             backbone = models.resnet50(weights=None)
#             print("⚠️ Using ResNet50 without pretrained weights")

#         # Backbone layers
#         self.conv1 = backbone.conv1
#         self.bn1 = backbone.bn1
#         self.relu = backbone.relu
#         self.maxpool = backbone.maxpool

#         self.layer1 = backbone.layer1
#         self.layer2 = backbone.layer2
#         self.layer3 = backbone.layer3
#         self.layer4 = backbone.layer4

#         self.avgpool = backbone.avgpool

#         self.num_features = backbone.fc.in_features

#         # Custom classifier
#         self.classifier = nn.Sequential(
#             nn.Dropout(0.5),
#             nn.Linear(self.num_features, 256),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(256, num_classes)
#         )

#         if freeze_backbone:

#             for param in self.parameters():
#                 param.requires_grad = False

#             for param in self.classifier.parameters():
#                 param.requires_grad = True

#             print("🔒 Backbone frozen")

#         self.gradients = None
#         self.activations = None


#     def save_gradient(self, grad):
#         self.gradients = grad


#     def forward(self, x):

#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#         x = self.maxpool(x)

#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)

#         x = self.layer4(x)

#         self.activations = x

#         if x.requires_grad:
#             x.register_hook(self.save_gradient)

#         x = self.avgpool(x)

#         x = torch.flatten(x, 1)

#         logits = self.classifier(x)

#         probs = torch.softmax(logits, dim=1)

#         return logits, probs, self.activations


#     def predict(self, x):

#         self.eval()

#         with torch.no_grad():

#             logits, probs, features = self.forward(x)

#             preds = torch.argmax(probs, dim=1)

#             confidence = probs[torch.arange(len(preds)), preds]

#         return preds, confidence, features

# def create_model(pretrained=True, freeze_backbone=False, device='cuda'):
#     """
#     Factory function to create and prepare the model
    
#     Args:
#         pretrained: Use ImageNet pretrained weights
#         freeze_backbone: Freeze backbone layers
#         device: 'cuda' or 'cpu'
    
#     Returns:
#         model: Ready-to-use model
#     """
    
#     # Create model
#     model = ResNet50FakeDetector(
#         num_classes=2,
#         pretrained=pretrained,
#         freeze_backbone=freeze_backbone
#     )
    
#     # Move to device
#     device = torch.device(device if torch.cuda.is_available() else 'cpu')
#     model = model.to(device)
    
#     print(f"\n📦 Model created and moved to {device}")
#     print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
#     print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
#     return model


# def test_model():
#     """Test the model architecture"""
    
#     print("=" * 60)
#     print("TESTING RESNET50 MODEL ARCHITECTURE")
#     print("=" * 60)
    
#     # Create model
#     model = create_model(pretrained=False, device='cpu')
    
#     # Create dummy input (batch_size=4, channels=3, height=224, width=224)
#     dummy_input = torch.randn(4, 3, 224, 224)
    
#     # Forward pass
#     print("\n📥 Testing forward pass...")
#     logits, probabilities, features = model(dummy_input)
    
#     print(f"Input shape: {dummy_input.shape}")
#     print(f"Logits shape: {logits.shape}")
#     print(f"Probabilities shape: {probabilities.shape}")
#     print(f"Features shape (for GradCAM): {features.shape}")
    
#     # Test prediction
#     print("\n🎯 Testing prediction...")
#     predicted_class, confidence, _ = model.predict(dummy_input)
    
#     print(f"Predicted classes: {predicted_class}")
#     print(f"Confidence scores: {confidence}")
    
#     # Test feature extraction
#     print("\n🔍 Feature extraction already verified via forward pass.")
#     print(f"Feature map shape: {features.shape}")
    
#     # Check class mapping
#     print("\n📋 Class mapping:")
#     print("   Class 0: REAL")
#     print("   Class 1: FAKE")
    
#     print("\n✅ Model test completed successfully!")
    
#     return model

# # Register with Model Registry
# from training.model_registry import ModelRegistry

# ModelRegistry.register(
#     name='resnet50',
#     model_class=ResNet50FakeDetector,
#     description='ResNet50 - Deep residual network with 50 layers',
#     default_config={
#         'pretrained': True,
#         'batch_size': 32,
#         'learning_rate': 0.0001,
#         'epochs': 20
#     }
# )

# if __name__ == "__main__":
#     model = test_model()












"""
ResNet50 Model for AI-generated Image Detection
Modified for binary classification with feature extraction for GradCAM
"""

import torch
import torch.nn as nn
import torchvision.models as models

class ResNet50FakeDetector(nn.Module):

    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=False):

        super().__init__()

        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V1
            backbone = models.resnet50(weights=weights)
            print("✅ Loaded pretrained ResNet50")
        else:
            backbone = models.resnet50(weights=None)
            print("⚠️ Using ResNet50 without pretrained weights")

        # Backbone layers
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.avgpool = backbone.avgpool
        self.num_features = backbone.fc.in_features
        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        if freeze_backbone:

            for param in self.parameters():
                param.requires_grad = False

            for param in self.classifier.parameters():
                param.requires_grad = True

            print("🔒 Backbone frozen")

        self.gradients = None
        self.activations = None


    def save_gradient(self, grad):
        self.gradients = grad


    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.layer4(x)

        self.activations = x

        if x.requires_grad:
            x.register_hook(self.save_gradient)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        logits = self.classifier(x)

        probs = torch.softmax(logits, dim=1)

        return logits, probs, self.activations


    def predict(self, x):

        self.eval()

        with torch.no_grad():

            logits, probs, features = self.forward(x)

            preds = torch.argmax(probs, dim=1)

            confidence = probs[torch.arange(len(preds), device=probs.device), preds]

        return preds, confidence, features

def create_model(pretrained=True, freeze_backbone=False, device='cuda'):
    """
    Factory function to create and prepare the model
    
    Args:
        pretrained: Use ImageNet pretrained weights
        freeze_backbone: Freeze backbone layers
        device: 'cuda' or 'cpu'
    
    Returns:
        model: Ready-to-use model
    """
    
    # Create model
    model = ResNet50FakeDetector(
        num_classes=2,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    
    # Move to device
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"\n📦 Model created and moved to {device}")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    return model


def test_model():
    """Test the model architecture"""
    
    print("=" * 60)
    print("TESTING RESNET50 MODEL ARCHITECTURE")
    print("=" * 60)
    
    # Create model
    model = create_model(pretrained=False, device='cpu')
    
    # Create dummy input (batch_size=4, channels=3, height=224, width=224)
    dummy_input = torch.randn(4, 3, 224, 224)
    
    # Forward pass
    print("\n📥 Testing forward pass...")
    logits, probabilities, features = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Features shape (for GradCAM): {features.shape}")
    
    # Test prediction
    print("\n🎯 Testing prediction...")
    predicted_class, confidence, _ = model.predict(dummy_input)
    
    print(f"Predicted classes: {predicted_class}")
    print(f"Confidence scores: {confidence}")
    
    # Test feature extraction
    print("\n🔍 Feature extraction already verified via forward pass.")
    print(f"Feature map shape: {features.shape}")
    
    # Check class mapping
    print("\n📋 Class mapping:")
    print("   Class 0: REAL")
    print("   Class 1: FAKE")
    
    print("\n✅ Model test completed successfully!")
    
    return model

# Register with Model Registry
from ai_model.training.model_registry import ModelRegistry

ModelRegistry.register(
    name='resnet50',
    model_class=ResNet50FakeDetector,
    description='ResNet50 - Deep residual network with 50 layers',
    default_config={
        'pretrained': True,
        'batch_size': 32,
        'learning_rate': 0.0001,
        'epochs': 20
    }
)

if __name__ == "__main__":
    model = test_model()