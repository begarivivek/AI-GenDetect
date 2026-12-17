# """
# Baseline CNN Model - Simple architecture for comparison
# Shows the improvement from simple CNN to advanced models
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class BaselineCNN(nn.Module):
#     """
#     Simple baseline CNN for fake image detection
#     4-layer convolutional network with batch normalization
#     """
    
#     def __init__(self, num_classes=2, input_channels=3, input_size=224, **kwargs):
#         """
#         Args:
#             num_classes: Number of output classes (2: REAL and FAKE)
#             input_channels: Number of input channels (3 for RGB)
#             input_size: Input image size (224x224)
#         """
#         super(BaselineCNN, self).__init__()
        
#         self.input_size = input_size
        
#         # Convolutional layers
#         self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
#         self.bn1 = nn.BatchNorm2d(32)
        
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
#         self.bn2 = nn.BatchNorm2d(64)
        
#         self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
#         self.bn3 = nn.BatchNorm2d(128)
        
#         self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
#         self.bn4 = nn.BatchNorm2d(256)
        
#         # Pooling
#         self.pool = nn.MaxPool2d(2, 2)
        
#         # Calculate flattened size after convolutions
#         # Input: 224x224
#         # After 4 pooling layers: 224/2/2/2/2 = 14
#         self.flattened_size = 256 * 14 * 14
        
#         # Fully connected layers
#         self.fc1 = nn.Linear(self.flattened_size, 512)
#         self.dropout1 = nn.Dropout(0.5)
#         self.fc2 = nn.Linear(512, 256)
#         self.dropout2 = nn.Dropout(0.3)
#         self.fc3 = nn.Linear(256, num_classes)
        
#         # Store gradients and activations for GradCAM
#         self.gradients = None
#         self.activations = None
#         self.target_layer = None
    
#     def forward(self, x):
#         """
#         Forward pass
#         """
#         # Conv block 1
#         x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
#         # Conv block 2
#         x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
#         # Conv block 3
#         x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
#         # Conv block 4 - store activations for GradCAM
#         x = self.conv4(x)
#         self.activations = x
#         x = F.relu(self.bn4(x))
#         x = self.pool(x)
        
#         # Flatten
#         x = x.view(-1, self.flattened_size)
        
#         # Fully connected layers
#         x = F.relu(self.fc1(x))
#         x = self.dropout1(x)
#         x = F.relu(self.fc2(x))
#         x = self.dropout2(x)
#         logits = self.fc3(x)
        
#         # Calculate probabilities
#         probabilities = torch.softmax(logits, dim=1)
        
#         return logits, probabilities, self.activations
    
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
#             x = self.pool(F.relu(self.bn1(self.conv1(x))))
#             x = self.pool(F.relu(self.bn2(self.conv2(x))))
#             x = self.pool(F.relu(self.bn3(self.conv3(x))))
#             x = self.conv4(x)
#             return x
    
#     def get_gradients(self, grad):
#         """Store gradients for GradCAM"""
#         self.gradients = grad


# def create_baseline_cnn(pretrained=False, freeze_backbone=False, device='cuda'):
#     """
#     Factory function to create Baseline CNN model
    
#     Note: pretrained and freeze_backbone are kept for API consistency,
#     but Baseline CNN doesn't have pretrained weights
#     """
#     model = BaselineCNN(num_classes=2)
    
#     device = torch.device(device if torch.cuda.is_available() else 'cpu')
#     model = model.to(device)
    
#     print(f"\n📦 Baseline CNN created on {device}")
#     print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
#     print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
#     return model


# # Register with Model Registry
# from training.model_registry import ModelRegistry

# ModelRegistry.register(
#     name='baseline_cnn',
#     model_class=BaselineCNN,
#     description='Baseline CNN - Simple 4-layer convolutional network',
#     default_config={
#         'pretrained': False,
#         'batch_size': 64,
#         'learning_rate': 0.001,
#         'epochs': 20
#     }
# )


# def test_baseline_cnn():
#     """Test the Baseline CNN model"""
#     print("=" * 60)
#     print("TESTING BASELINE CNN MODEL")
#     print("=" * 60)
    
#     model = create_baseline_cnn(device='cpu')
    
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
    
#     print("\n✅ Baseline CNN test completed!")


# if __name__ == "__main__":
#     test_baseline_cnn()





















"""
Baseline CNN Model - Simple architecture for comparison
Shows the improvement from simple CNN to advanced models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineCNN(nn.Module):
    """
    Simple baseline CNN for fake image detection
    4-layer convolutional network with batch normalization
    """
    
    def __init__(self, num_classes=2, input_channels=3, input_size=224, **kwargs):
        """
        Args:
            num_classes: Number of output classes (2: REAL and FAKE)
            input_channels: Number of input channels (3 for RGB)
            input_size: Input image size (224x224)
        """
        super(BaselineCNN, self).__init__()
        
        self.input_size = input_size
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Calculate flattened size after convolutions
        # Input: 224x224
        # After 4 pooling layers: 224/2/2/2/2 = 14
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_size, input_size)
            dummy = self.pool(F.relu(self.bn1(self.conv1(dummy))))
            dummy = self.pool(F.relu(self.bn2(self.conv2(dummy))))
            dummy = self.pool(F.relu(self.bn3(self.conv3(dummy))))
            dummy = self.pool(F.relu(self.bn4(self.conv4(dummy))))
            self.flattened_size = dummy.view(1, -1).size(1)
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flattened_size, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(256, num_classes)
        
        # Store gradients and activations for GradCAM
        self.activations = None
        self.target_layer = None
    
    def forward(self, x):
        """
        Forward pass
        """
        # Conv block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
        # Conv block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        # Conv block 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Conv block 4 - store activations for GradCAM
        x = self.conv4(x)
        self.activations = x
        if x.requires_grad:
            x.register_hook(self.get_gradients)
        x = F.relu(self.bn4(x))
        x = self.pool(x)
        
        # Flatten
        x = torch.flatten(x, 1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        logits = self.fc3(x)
        
        # Calculate probabilities
        probabilities = torch.softmax(logits, dim=1)
        
        return logits, probabilities, self.activations
    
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
            x = self.pool(F.relu(self.bn1(self.conv1(x))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            x = self.pool(F.relu(self.bn3(self.conv3(x))))
            x = self.conv4(x)
            return x
    
    def get_gradients(self, grad):
        """Store gradients for GradCAM"""
        self.gradients = grad


def create_baseline_cnn(pretrained=False, freeze_backbone=False, device='cuda'):
    """
    Factory function to create Baseline CNN model
    
    Note: pretrained and freeze_backbone are kept for API consistency,
    but Baseline CNN doesn't have pretrained weights
    """
    model = BaselineCNN(num_classes=2)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"\n📦 Baseline CNN created on {device}")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    return model


# Register with Model Registry
from ai_model.training.model_registry import ModelRegistry

ModelRegistry.register(
    name='baseline_cnn',
    model_class=BaselineCNN,
    description='Baseline CNN - Simple 4-layer convolutional network',
    default_config={
        'pretrained': False,
        'batch_size': 64,
        'learning_rate': 0.001,
        'epochs': 20
    }
)


def test_baseline_cnn():
    """Test the Baseline CNN model"""
    print("=" * 60)
    print("TESTING BASELINE CNN MODEL")
    print("=" * 60)
    
    model = create_baseline_cnn(device='cpu')
    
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
    
    print("\n✅ Baseline CNN test completed!")


if __name__ == "__main__":
    test_baseline_cnn()