# """
# Training configuration for fake image detection model
# """

# import torch

# class TrainingConfig:
#     """Centralized configuration for training"""
    
#     # ==============================
#     # 📂 Dataset paths
#     # ==============================
#     CIFAKE_ROOT = 'datasets/cifake'
#     TINY_GENIMAGE_ROOT = 'datasets/tiny-genimage'
    
#     # ==============================
#     # 🧠 Model configuration
#     # ==============================
#     MODEL_NAME = 'resnet50'  # Options: 'resnet50', 'efficientnet', 'baseline_cnn'
#     IMAGE_SIZE = 224
#     NUM_CLASSES = 2
    
#     # ==============================
#     # ⚙️ Training hyperparameters (default)
#     # ==============================
#     BATCH_SIZE = 32
#     EPOCHS = 20
#     LEARNING_RATE = 0.0001
#     WEIGHT_DECAY = 0.0001
    
#     # ==============================
#     # 📉 Learning rate scheduling
#     # ==============================
#     USE_SCHEDULER = True
#     SCHEDULER_PATIENCE = 3
#     SCHEDULER_FACTOR = 0.5
    
#     # ==============================
#     # ⏹️ Early stopping
#     # ==============================
#     USE_EARLY_STOPPING = True
#     EARLY_STOPPING_PATIENCE = 5
    
#     # ==============================
#     # ⚖️ Class balancing
#     # ==============================
#     BALANCE_STRATEGY = 'weighted'  # 'weighted' or 'oversample'
    
#     # ==============================
#     # 🎨 Data augmentation
#     # ==============================
#     USE_AUGMENTATION = True
#     ROTATION_DEGREES = 10
#     COLOR_JITTER = 0.2
    
#     # ==============================
#     # 💾 Checkpointing
#     # ==============================
#     CHECKPOINT_DIR = 'ai_model/checkpoints'
#     CHECKPOINT_NAME = 'cifake_model.pth'   # 🔥 generic now (important)
#     BEST_MODEL_NAME = 'best_model.pth'
    
#     # ==============================
#     # 📊 Logging
#     # ==============================
#     LOG_INTERVAL = 50
#     SAVE_INTERVAL = 1
    
#     # ==============================
#     # 💻 Device
#     # ==============================
#     DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
#     # ==============================
#     # ⚡ Advanced training
#     # ==============================
#     GRADIENT_ACCUMULATION_STEPS = 1
#     USE_AMP = True if DEVICE == 'cuda' else False
    
#     # ==============================
#     # 🚀 INIT
#     # ==============================
#     def __init__(self):
#         # Apply model-specific config automatically
#         self.apply_model_config()

#         print("\n" + "=" * 60)
#         print("TRAINING CONFIGURATION")
#         print("=" * 60)
#         print(f"Model: {self.MODEL_NAME}")
#         print(f"Available Models: {self.get_available_models()}")
#         print(f"Image Size: {self.IMAGE_SIZE}")
#         print(f"Batch Size: {self.BATCH_SIZE}")
#         print(f"Epochs: {self.EPOCHS}")
#         print(f"Learning Rate: {self.LEARNING_RATE}")
#         print(f"Device: {self.DEVICE}")
#         print(f"Balance Strategy: {self.BALANCE_STRATEGY}")
#         print(f"AMP Enabled: {self.USE_AMP}")
#         print("=" * 60)

#     # ==============================
#     # 📋 AVAILABLE MODELS
#     # ==============================
#     @staticmethod
#     def get_available_models():
#         return ['resnet50', 'efficientnet', 'baseline_cnn']
    
#     # ==============================
#     # 🎯 MODEL-SPECIFIC CONFIG
#     # ==============================
#     def get_model_specific_config(self):
#         return {
#             'resnet50': {
#                 'learning_rate': 0.0001,
#                 'batch_size': 32,
#             },
#             'efficientnet': {
#                 'learning_rate': 0.0001,
#                 'batch_size': 32,
#             },
#             'baseline_cnn': {
#                 'learning_rate': 0.001,
#                 'batch_size': 64,
#             }
#         }
    
#     # ==============================
#     # 🔄 APPLY MODEL CONFIG
#     # ==============================
#     def apply_model_config(self):
#         config = self.get_model_specific_config().get(self.MODEL_NAME, {})

#         if 'learning_rate' in config:
#             self.LEARNING_RATE = config['learning_rate']
        
#         if 'batch_size' in config:
#             self.BATCH_SIZE = config['batch_size']


# # ==============================
# # 🧪 EXPERIMENT CONFIGS
# # ==============================
# class ExperimentConfig:
    
#     @staticmethod
#     def get_fast_experiment():
#         config = TrainingConfig()
#         config.EPOCHS = 3
#         config.BATCH_SIZE = 16
#         config.LOG_INTERVAL = 10
#         return config
    
#     @staticmethod
#     def get_robust_experiment():
#         config = TrainingConfig()
#         config.ROTATION_DEGREES = 20
#         config.COLOR_JITTER = 0.3
#         config.BALANCE_STRATEGY = 'weighted'
#         return config
    
#     @staticmethod
#     def get_high_accuracy_experiment():
#         config = TrainingConfig()
#         config.EPOCHS = 50
#         config.LEARNING_RATE = 0.00005
#         config.SCHEDULER_PATIENCE = 5
#         config.EARLY_STOPPING_PATIENCE = 10
#         return config












"""
Training configuration for fake image detection model
"""

import torch

class TrainingConfig:
    """Centralized configuration for training"""
    
    # ==============================
    # 📂 Dataset paths
    # ==============================
    CIFAKE_ROOT = 'datasets/cifake'
    TINY_GENIMAGE_ROOT = 'datasets/tiny-genimage'
    
    # ==============================
    # 🧠 Model configuration
    # ==============================
    MODEL_NAME = 'resnet50'  # Options: 'resnet50', 'efficientnet', 'baseline_cnn'
    IMAGE_SIZE = 224
    NUM_CLASSES = 2
    
    # ==============================
    # ⚙️ Training hyperparameters (default)
    # ==============================
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 0.0001
    WEIGHT_DECAY = 0.0001
    # Training strategy
    FREEZE_BACKBONE = True
    # ==============================
    # 📉 Learning rate scheduling
    # ==============================
    USE_SCHEDULER = True
    SCHEDULER_PATIENCE = 3
    SCHEDULER_FACTOR = 0.5
    
    # ==============================
    # ⏹️ Early stopping
    # ==============================
    USE_EARLY_STOPPING = True
    EARLY_STOPPING_PATIENCE = 5
    
    # ==============================
    # ⚖️ Class balancing
    # ==============================
    BALANCE_STRATEGY = 'weighted'  # 'weighted' or 'oversample'
    
    # ==============================
    # 🎨 Data augmentation
    # ==============================
    USE_AUGMENTATION = True
    ROTATION_DEGREES = 10
    COLOR_JITTER = 0.2
    
    # ==============================
    # 💾 Checkpointing
    # ==============================
    CHECKPOINT_DIR = 'ai_model/checkpoints'
    CHECKPOINT_NAME = 'cifake_model.pth'   # 🔥 generic now (important)
    BEST_MODEL_NAME = 'best_model.pth'
    
    # ==============================
    # 📊 Logging
    # ==============================
    LOG_INTERVAL = 50
    SAVE_INTERVAL = 1
    
    # ==============================
    # 💻 Device
    # ==============================
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # ==============================
    # ⚡ Advanced training
    # ==============================
    GRADIENT_ACCUMULATION_STEPS = 1
    USE_AMP = True if DEVICE == 'cuda' else False
    
    # ==============================
    # 🚀 INIT
    # ==============================
    def __init__(self, model_name=None):
        if model_name:
          self.MODEL_NAME = model_name
        # Apply model-specific config automatically
        self.apply_model_config()

        print("\n" + "=" * 60)
        print("TRAINING CONFIGURATION")
        print("=" * 60)
        print(f"Model: {self.MODEL_NAME}")
        print(f"Available Models: {self.get_available_models()}")
        print(f"Image Size: {self.IMAGE_SIZE}")
        print(f"Batch Size: {self.BATCH_SIZE}")
        print(f"Epochs: {self.EPOCHS}")
        print(f"Learning Rate: {self.LEARNING_RATE}")
        print(f"Device: {self.DEVICE}")
        print(f"Balance Strategy: {self.BALANCE_STRATEGY}")
        print(f"AMP Enabled: {self.USE_AMP}")
        print("=" * 60)

    # ==============================
    # 📋 AVAILABLE MODELS
    # ==============================
    @staticmethod
    def get_available_models():
        return ['resnet50', 'efficientnet', 'baseline_cnn']
    
    # ==============================
    # 🎯 MODEL-SPECIFIC CONFIG
    # ==============================
    def get_model_specific_config(self):
        return {
            'resnet50': {
                'learning_rate': 0.0001,
                'batch_size': 32,
            },
            'efficientnet': {
                'learning_rate': 0.0001,
                'batch_size': 32,
            },
            'baseline_cnn': {
                'learning_rate': 0.001,
                'batch_size': 64,
            }
        }
    
    # ==============================
    # 🔄 APPLY MODEL CONFIG
    # ==============================
    def apply_model_config(self):
        config = self.get_model_specific_config().get(self.MODEL_NAME, {})

        if 'learning_rate' in config:
            self.LEARNING_RATE = config['learning_rate']
        
        if 'batch_size' in config and self.BATCH_SIZE == 32:
            self.BATCH_SIZE = config['batch_size']


# ==============================
# 🧪 EXPERIMENT CONFIGS
# ==============================
class ExperimentConfig:
    
    @staticmethod
    def get_fast_experiment():
        config = TrainingConfig()
        config.EPOCHS = 3
        config.BATCH_SIZE = 16
        config.LOG_INTERVAL = 10
        return config
    
    @staticmethod
    def get_robust_experiment():
        config = TrainingConfig()
        config.ROTATION_DEGREES = 20
        config.COLOR_JITTER = 0.3
        config.BALANCE_STRATEGY = 'weighted'
        return config
    
    @staticmethod
    def get_high_accuracy_experiment():
        config = TrainingConfig()
        config.EPOCHS = 50
        config.LEARNING_RATE = 0.00005
        config.SCHEDULER_PATIENCE = 5
        config.EARLY_STOPPING_PATIENCE = 10
        return config