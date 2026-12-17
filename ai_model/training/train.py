# """
# Training script for AI-generated image detection model
# Supports multiple models: ResNet50, EfficientNet-B0, Baseline CNN
# Compatible with both local and Colab environments
# """

# import sys
# import os
# import argparse
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader
# from torch.cuda.amp import GradScaler, autocast
# import numpy as np
# from tqdm import tqdm
# import matplotlib.pyplot as plt
# from datetime import datetime
# import json

# # Add parent directory to path
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from datasets.combined_dataset import get_dataloaders
# from training.config import TrainingConfig
# from utils.metrics import calculate_metrics, plot_confusion_matrix

# from training.model_registry import ModelRegistry
# # Import models to trigger registration
# from models import resnet50
# from models import efficientnet
# from models import baseline_cnn
# class Trainer:
#     """Trainer that supports multiple model architectures"""
    
#     def __init__(self, config, model_name='resnet50'):
#         """
#         Initialize trainer
        
#         Args:
#             config: Training configuration
#             model_name: Name of model to train ('resnet50', 'efficientnet', 'baseline_cnn')
#         """
#         self.config = config
#         self.model_name = model_name
#         self.device = torch.device(config.DEVICE)
        
#         # Create checkpoint directory for this model
#         self.checkpoint_dir = os.path.join(config.CHECKPOINT_DIR, model_name)
#         os.makedirs(self.checkpoint_dir, exist_ok=True)
        
#         # Initialize model
#         print("\n" + "="*60)
#         print(f"INITIALIZING {model_name.upper()} MODEL")
#         print("="*60)
#         print(f"🚀 Loading model from registry: {model_name}")
#         self.model = ModelRegistry.get_model(
#             model_name,
#             num_classes=config.NUM_CLASSES,
#             pretrained=False
#         )

#         self.model = self.model.to(self.device)
        
#         # Get model-specific hyperparameters
#         model_config = self._get_model_config()
        
#         # Loss function
#         self.criterion = nn.CrossEntropyLoss()
        
#         # Optimizer with model-specific learning rate
#         self.optimizer = optim.AdamW(
#             self.model.parameters(),
#             lr=model_config.get('learning_rate', config.LEARNING_RATE),
#             weight_decay=config.WEIGHT_DECAY
#         )
        
#         # Learning rate scheduler
#         if config.USE_SCHEDULER:
#             self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
#                 self.optimizer,
#                 mode='min',
#                 factor=config.SCHEDULER_FACTOR,
#                 patience=config.SCHEDULER_PATIENCE,
#                 verbose=True
#             )
#         else:
#             self.scheduler = None
        
#         # Mixed precision training
#         self.scaler = GradScaler(enabled=config.USE_AMP)
        
#         # Training history
#         self.history = {
#             'train_loss': [],
#             'train_acc': [],
#             'val_loss': [],
#             'val_acc': [],
#             'val_precision': [],
#             'val_recall': [],
#             'val_f1': [],
#             'learning_rates': []
#         }
        
#         print(f"\n✅ {model_name.upper()} Trainer initialized on {self.device}")
    
#     def _get_model_config(self):
#         """Get model-specific hyperparameters"""
#         configs = {
#             'resnet50': {
#                 'learning_rate': 0.0001,
#                 'batch_size': 32,
#                 'gradient_clip': 1.0,
#                 'description': 'Deep residual network with 50 layers'
#             },
#             'efficientnet': {
#                 'learning_rate': 0.0001,
#                 'batch_size': 32,
#                 'gradient_clip': 1.0,
#                 'description': 'Efficient scaling architecture'
#             },
#             'baseline_cnn': {
#                 'learning_rate': 0.001,
#                 'batch_size': 64,
#                 'gradient_clip': 0.5,
#                 'description': 'Simple 4-layer convolutional network'
#             }
#         }
#         return configs.get(self.model_name, configs['resnet50'])
    
#     def train_epoch(self, train_loader, epoch):
#         """Train for one epoch"""
#         self.model.train()
#         total_loss = 0
#         correct = 0
#         total = 0
        
#         pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS} [{self.model_name}]')
        
#         for batch_idx, (images, labels, sources, _) in enumerate(pbar):
#             images = images.to(self.device)
#             labels = labels.to(self.device)
            
#             # Mixed precision training
#             if self.scaler:
#                 with autocast(enabled=self.config.USE_AMP):
#                     logits, probabilities, _ = self.model(images)
#                     loss = self.criterion(logits, labels)
                
#                 self.scaler.scale(loss).backward()
                
#                 if (batch_idx + 1) % self.config.GRADIENT_ACCUMULATION_STEPS == 0:
#                     # Gradient clipping
#                     self.scaler.unscale_(self.optimizer)
#                     torch.nn.utils.clip_grad_norm_(
#                         self.model.parameters(), 
#                         self._get_model_config().get('gradient_clip', 1.0)
#                     )
#                     self.scaler.step(self.optimizer)
#                     self.scaler.update()
#                     self.optimizer.zero_grad()
#             else:
#                 logits, probabilities, _ = self.model(images)
#                 loss = self.criterion(logits, labels)
                
#                 loss.backward()
                
#                 # Gradient clipping
#                 torch.nn.utils.clip_grad_norm_(
#                     self.model.parameters(), 
#                     self._get_model_config().get('gradient_clip', 1.0)
#                 )
                
#                 if (batch_idx + 1) % self.config.GRADIENT_ACCUMULATION_STEPS == 0:
#                     self.optimizer.step()
#                     self.optimizer.zero_grad()
            
#             # Statistics
#             total_loss += loss.item()
#             predicted = torch.argmax(probabilities, 1)
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()
            
#             # Update progress bar
#             pbar.set_postfix({
#                 'loss': total_loss/(batch_idx+1),
#                 'acc': 100.*correct/total
#             })
        
#         epoch_loss = total_loss / len(train_loader)
#         epoch_acc = 100. * correct / total
        
#         return epoch_loss, epoch_acc
    
#     def validate(self, val_loader, epoch, val_name='Validation'):
#         """Validate the model"""
#         self.model.eval()
#         total_loss = 0
#         all_preds = []
#         all_labels = []
#         all_sources = []
        
#         with torch.no_grad():
#             pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS} [{self.model_name} {val_name}]')
            
#             for images, labels, sources, _ in pbar:
#                 images = images.to(self.device)
#                 labels = labels.to(self.device)
                
#                 logits, probabilities, _ = self.model(images)
#                 loss = self.criterion(logits, labels)
                
#                 total_loss += loss.item()
#                 predicted = torch.argmax(probabilities, 1)
                
#                 all_preds.extend(predicted.cpu().numpy())
#                 all_labels.extend(labels.cpu().numpy())
#                 all_sources.extend(sources.cpu().numpy())
        
#         # Calculate metrics
#         metrics = calculate_metrics(all_labels, all_preds)
        
#         epoch_loss = total_loss / len(val_loader)
        
#         return epoch_loss, metrics
    
#     def train(self, train_loader, val_loader, test_loader):
#         """Main training loop"""
#         print("\n" + "="*60)
#         print(f"STARTING TRAINING: {self.model_name.upper()}")
#         print("="*60)
        
#         best_val_acc = 0
#         patience_counter = 0
        
#         for epoch in range(self.config.EPOCHS):
#             print(f"\n{'='*60}")
#             print(f"Epoch {epoch+1}/{self.config.EPOCHS} - {self.model_name}")
#             print(f"{'='*60}")
            
#             # Train
#             train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
#             # Validate on CIFAKE test
#             val_loss, val_metrics = self.validate(test_loader, epoch, 'CIFAKE Test')
            
#             # Validate on Tiny GenImage val (generalization)
#             gen_loss, gen_metrics = self.validate(val_loader, epoch, 'Tiny GenImage')
            
#             # Update learning rate
#             if self.scheduler:
#                 self.scheduler.step(val_loss)
            
#             # Save history
#             self.history['train_loss'].append(train_loss)
#             self.history['train_acc'].append(train_acc)
#             self.history['val_loss'].append(val_loss)
#             self.history['val_acc'].append(val_metrics['accuracy'])
#             self.history['val_precision'].append(val_metrics['precision'])
#             self.history['val_recall'].append(val_metrics['recall'])
#             self.history['val_f1'].append(val_metrics['f1'])
#             self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
#             # Print results
#             print(f"\n📊 Results:")
#             print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
#             print(f"  CIFAKE Test - Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
#             print(f"  GenImage Val - Loss: {gen_loss:.4f}, Acc: {gen_metrics['accuracy']:.2f}%")
#             print(f"  Precision: {val_metrics['precision']:.4f}, Recall: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}")
            
#             # Save best model
#             if val_metrics['accuracy'] > best_val_acc:
#                 best_val_acc = val_metrics['accuracy']
#                 self.save_checkpoint(epoch, is_best=True)
#                 patience_counter = 0
#                 print(f"✨ New best model! Accuracy: {best_val_acc:.2f}%")
#             else:
#                 patience_counter += 1
            
#             # Early stopping
#             if self.config.USE_EARLY_STOPPING and patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
#                 print(f"\n🛑 Early stopping triggered after {epoch+1} epochs")
#                 break
            
#             # Regular checkpoint
#             if (epoch + 1) % self.config.SAVE_INTERVAL == 0:
#                 self.save_checkpoint(epoch)
        
#         print("\n" + "="*60)
#         print(f"TRAINING COMPLETED FOR {self.model_name.upper()}!")
#         print(f"Best validation accuracy: {best_val_acc:.2f}%")
#         print("="*60)
        
#         return self.history
    
#     def save_checkpoint(self, epoch, is_best=False):
#         """Save model checkpoint"""
#         checkpoint = {
#             'model_name': self.model_name,
#             'epoch': epoch,
#             'model_state_dict': self.model.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#             'history': self.history,
#             'config': self.config.__dict__
#         }
        
#         if is_best:
#             filename = os.path.join(self.checkpoint_dir, 'best_model.pth')
#         else:
#             filename = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
        
#         torch.save(checkpoint, filename)
#         print(f"💾 Checkpoint saved: {filename}")
    
#     def plot_training_history(self):
#         """Plot training curves"""
#         fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
#         # Loss
#         axes[0,0].plot(self.history['train_loss'], label='Train Loss')
#         axes[0,0].plot(self.history['val_loss'], label='Val Loss')
#         axes[0,0].set_title(f'{self.model_name.upper()} - Loss')
#         axes[0,0].legend()
#         axes[0,0].grid(True)
        
#         # Accuracy
#         axes[0,1].plot(self.history['train_acc'], label='Train Acc')
#         axes[0,1].plot(self.history['val_acc'], label='Val Acc')
#         axes[0,1].set_title(f'{self.model_name.upper()} - Accuracy (%)')
#         axes[0,1].legend()
#         axes[0,1].grid(True)
        
#         # Precision/Recall/F1
#         axes[1,0].plot(self.history['val_precision'], label='Precision')
#         axes[1,0].plot(self.history['val_recall'], label='Recall')
#         axes[1,0].plot(self.history['val_f1'], label='F1')
#         axes[1,0].set_title(f'{self.model_name.upper()} - Metrics')
#         axes[1,0].legend()
#         axes[1,0].grid(True)
        
#         # Learning Rate
#         axes[1,1].plot(self.history['learning_rates'])
#         axes[1,1].set_title(f'{self.model_name.upper()} - Learning Rate')
#         axes[1,1].set_yscale('log')
#         axes[1,1].grid(True)
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(self.checkpoint_dir, 'training_history.png'))
#         plt.show()


# def train_model(model_name='resnet50', epochs=20, batch_size=None, fast=False):
#     """
#     Train a specific model
    
#     Args:
#         model_name: 'resnet50', 'efficientnet', or 'baseline_cnn'
#         epochs: Number of epochs
#         batch_size: Batch size (overrides config)
#         fast: Fast training for testing
#     """
#     print("\n" + "="*60)
#     print(f"TRAINING {model_name.upper()}")
#     print("="*60)
    
#     # Configuration
#     config = TrainingConfig()
#     config.MODEL_NAME = model_name
    
#     if fast:
#         config.EPOCHS = 3
#         config.BATCH_SIZE = 16
#     else:
#         config.EPOCHS = epochs
#         if batch_size:
#             config.BATCH_SIZE = batch_size
    
#     # Get model-specific config
#     model_configs = {
#         'resnet50': {'batch_size': 32, 'learning_rate': 0.0001},
#         'efficientnet': {'batch_size': 32, 'learning_rate': 0.0001},
#         'baseline_cnn': {'batch_size': 64, 'learning_rate': 0.001}
#     }
    
#     if model_name in model_configs:
#         config.BATCH_SIZE = batch_size if batch_size else model_configs[model_name]['batch_size']
#         config.LEARNING_RATE = model_configs[model_name]['learning_rate']
    
#     # Create dataloaders
#     print("\n📂 Loading datasets...")
#     train_loader, test_loader, val_loader = get_dataloaders(
#         batch_size=config.BATCH_SIZE,
#         cifake_root=config.CIFAKE_ROOT,
#         tiny_root=config.TINY_GENIMAGE_ROOT,
#         image_size=config.IMAGE_SIZE,
#         balance_strategy=config.BALANCE_STRATEGY,
#         num_workers=2 if config.DEVICE == 'cuda' else 0
#     )
    
#     # Create trainer
#     trainer = Trainer(config, model_name)
    
#     # Train
#     history = trainer.train(train_loader, val_loader, test_loader)
    
#     # Plot
#     trainer.plot_training_history()
    
#     return trainer, history


# def train_all_models(epochs=20, fast=False):
#     """
#     Train all three models sequentially
#     """
#     models = ['baseline_cnn', 'resnet50', 'efficientnet']
#     results = {}
    
#     print("\n" + "="*70)
#     print("🎯 TRAINING ALL MODELS")
#     print("="*70)
    
#     for idx, model_name in enumerate(models):
#         print("\n" + "="*70)
#         print(f"📊 Model {idx+1}/{len(models)}: {model_name.upper()}")
#         print("="*70)
        
#         trainer, history = train_model(model_name, epochs=epochs, fast=fast)
        
#         # Get best accuracy from history
#         best_acc = max(history['val_acc']) if history['val_acc'] else 0
        
#         results[model_name] = {
#             'best_accuracy': best_acc,
#             'trainer': trainer,
#             'checkpoint_path': f"ai_model/checkpoints/{model_name}/best_model.pth",
#             'history': history
#         }
    
#     # Print comparison
#     print("\n" + "="*70)
#     print("📊 MODEL COMPARISON RESULTS")
#     print("="*70)
#     print(f"{'Model':<20} {'Best Accuracy':<20}")
#     print("-"*40)
#     for model_name, result in results.items():
#         print(f"{model_name:<20} {result['best_accuracy']:.2f}%")
#     print("="*70)
    
#     return results


# def main():
#     parser = argparse.ArgumentParser(description='Train fake image detection models')
#     parser.add_argument('--model', type=str, default='resnet50',
#                         choices=['resnet50', 'efficientnet', 'baseline_cnn', 'all'],
#                         help='Model to train')
#     parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
#     parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
#     parser.add_argument('--fast', action='store_true', help='Fast training for testing')
    
#     args = parser.parse_args()
    
#     if args.model == 'all':
#         train_all_models(epochs=args.epochs, fast=args.fast)
#     else:
#         train_model(
#             model_name=args.model,
#             epochs=args.epochs,
#             batch_size=args.batch_size,
#             fast=args.fast
#         )


# if __name__ == "__main__":
#     main()
























"""
Training script for AI-generated image detection model
Supports multiple models: ResNet50, EfficientNet-B0, Baseline CNN
Compatible with both local and Colab environments
"""

import sys
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.datasets.combined_dataset import get_dataloaders
from ai_model.training.config import TrainingConfig
from ai_model.utils.metrics import calculate_metrics, plot_confusion_matrix

from ai_model.training.model_registry import ModelRegistry
# Import models to trigger registration
from ai_model.models import resnet50
from ai_model.models import efficientnet
from ai_model.models import baseline_cnn
class Trainer:
    """Trainer that supports multiple model architectures"""
    
    def __init__(self, config, model_name='resnet50'):
        """
        Initialize trainer
        
        Args:
            config: Training configuration
            model_name: Name of model to train ('resnet50', 'efficientnet', 'baseline_cnn')
        """
        self.config = config
        self.model_name = model_name
        self.device = torch.device(config.DEVICE)
        
        # Create checkpoint directory for this model
        self.checkpoint_dir = os.path.join(config.CHECKPOINT_DIR, model_name)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Initialize model
        print("\n" + "="*60)
        print(f"INITIALIZING {model_name.upper()} MODEL")
        print("="*60)
        print(f"🚀 Loading model from registry: {model_name}")
        self.model = ModelRegistry.get_model(
            model_name,
            num_classes=config.NUM_CLASSES,
            pretrained=True,
            freeze_backbone=config.FREEZE_BACKBONE
        )

        self.model = self.model.to(self.device)
        
        self.model_config = self._get_model_config()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer with model-specific learning rate
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.model_config.get('learning_rate', config.LEARNING_RATE),
            weight_decay=config.WEIGHT_DECAY
        )
        
        # Learning rate scheduler
        if config.USE_SCHEDULER:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=config.SCHEDULER_FACTOR,
                patience=config.SCHEDULER_PATIENCE
            )
        else:
            self.scheduler = None
        
        # Mixed precision training
        self.scaler = GradScaler(device="cuda", enabled=config.USE_AMP)
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': [],
            'learning_rates': []
        }
        
        print(f"\n✅ {model_name.upper()} Trainer initialized on {self.device}")
    
    def _get_model_config(self):
        """Get model-specific hyperparameters"""
        configs = {
            'resnet50': {
                'learning_rate': 0.0001,
                'batch_size': 32,
                'gradient_clip': 1.0,
                'description': 'Deep residual network with 50 layers'
            },
            'efficientnet': {
                'learning_rate': 0.0001,
                'batch_size': 32,
                'gradient_clip': 1.0,
                'description': 'Efficient scaling architecture'
            },
            'baseline_cnn': {
                'learning_rate': 0.001,
                'batch_size': 64,
                'gradient_clip': 0.5,
                'description': 'Simple 4-layer convolutional network'
            }
        }
        return configs.get(self.model_name, configs['resnet50'])
    
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS} [{self.model_name}]')
        
        for batch_idx, batch in enumerate(pbar):
            if len(batch) == 4:
                images, labels, sources, _ = batch
            else:
                images, labels, sources = batch
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Mixed precision training
            if self.scaler:
                with autocast(device_type='cuda', enabled=self.config.USE_AMP):
                    logits, probabilities, _ = self.model(images)
                    loss = self.criterion(logits, labels)
                
                self.scaler.scale(loss).backward()
                
                if (batch_idx + 1) % self.config.GRADIENT_ACCUMULATION_STEPS == 0:
                    # Gradient clipping
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.model_config.get('gradient_clip', 1.0)
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                logits, probabilities, _ = self.model(images)
                loss = self.criterion(logits, labels)
                
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.model_config.get('gradient_clip', 1.0)
                )
                
                if (batch_idx + 1) % self.config.GRADIENT_ACCUMULATION_STEPS == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            # Statistics
            total_loss += loss.item()
            predicted = torch.argmax(probabilities, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss/(batch_idx+1),
                'acc': 100.*correct/total
            })
        
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader, epoch, val_name='Validation'):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_sources = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS} [{self.model_name} {val_name}]')
            
            for batch in pbar:
                if len(batch) == 4:
                    images, labels, sources, _ = batch
                else:
                    images, labels, sources = batch
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                logits, probabilities, _ = self.model(images)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                predicted = torch.argmax(probabilities, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_sources.extend(sources)
        
        # Calculate metrics
        metrics = calculate_metrics(all_labels, all_preds)
        
        epoch_loss = total_loss / len(val_loader)
        
        return epoch_loss, metrics
    
    def train(self, train_loader, val_loader, test_loader):
        """Main training loop"""
        print("\n" + "="*60)
        print(f"STARTING TRAINING: {self.model_name.upper()}")
        print("="*60)
        
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(self.config.EPOCHS):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.config.EPOCHS} - {self.model_name}")
            print(f"{'='*60}")
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            # Validate on CIFAKE test
            val_loss, val_metrics = self.validate(test_loader, epoch, 'CIFAKE Test')
            
            # Validate on Tiny GenImage val (generalization)
            gen_loss, gen_metrics = self.validate(val_loader, epoch, 'Tiny GenImage')
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step(val_loss)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_precision'].append(val_metrics['precision'])
            self.history['val_recall'].append(val_metrics['recall'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
            # Print results
            print(f"\n📊 Results:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  CIFAKE Test - Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
            print(f"  GenImage Val - Loss: {gen_loss:.4f}, Acc: {gen_metrics['accuracy']:.2f}%")
            print(f"  Precision: {val_metrics['precision']:.4f}, Recall: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}")
            
            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                self.save_checkpoint(epoch, is_best=True)
                patience_counter = 0
                print(f"✨ New best model! Accuracy: {best_val_acc:.2f}%")
            else:
                patience_counter += 1
            
            # Early stopping
            if self.config.USE_EARLY_STOPPING and patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                print(f"\n🛑 Early stopping triggered after {epoch+1} epochs")
                break
            
            # Regular checkpoint
            if (epoch + 1) % self.config.SAVE_INTERVAL == 0:
                self.save_checkpoint(epoch)
        
        print("\n" + "="*60)
        print(f"TRAINING COMPLETED FOR {self.model_name.upper()}!")
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
        print("="*60)
        
        return self.history
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'model_name': self.model_name,
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'config': self.config.__dict__
        }
        
        if is_best:
            filename = os.path.join(self.checkpoint_dir, 'best_model.pth')
        else:
            filename = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
        
        torch.save(checkpoint, filename)
        print(f"💾 Checkpoint saved: {filename}")
    
    def plot_training_history(self):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0,0].plot(self.history['train_loss'], label='Train Loss')
        axes[0,0].plot(self.history['val_loss'], label='Val Loss')
        axes[0,0].set_title(f'{self.model_name.upper()} - Loss')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Accuracy
        axes[0,1].plot(self.history['train_acc'], label='Train Acc')
        axes[0,1].plot(self.history['val_acc'], label='Val Acc')
        axes[0,1].set_title(f'{self.model_name.upper()} - Accuracy (%)')
        axes[0,1].legend()
        axes[0,1].grid(True)
        
        # Precision/Recall/F1
        axes[1,0].plot(self.history['val_precision'], label='Precision')
        axes[1,0].plot(self.history['val_recall'], label='Recall')
        axes[1,0].plot(self.history['val_f1'], label='F1')
        axes[1,0].set_title(f'{self.model_name.upper()} - Metrics')
        axes[1,0].legend()
        axes[1,0].grid(True)
        
        # Learning Rate
        axes[1,1].plot(self.history['learning_rates'])
        axes[1,1].set_title(f'{self.model_name.upper()} - Learning Rate')
        axes[1,1].set_yscale('log')
        axes[1,1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.checkpoint_dir, 'training_history.png'))
        plt.show()


def train_model(model_name='resnet50', epochs=20, batch_size=None, fast=False):
    """
    Train a specific model
    
    Args:
        model_name: 'resnet50', 'efficientnet', or 'baseline_cnn'
        epochs: Number of epochs
        batch_size: Batch size (overrides config)
        fast: Fast training for testing
    """
    print("\n" + "="*60)
    print(f"TRAINING {model_name.upper()}")
    print("="*60)
    
    # Configuration
    config = TrainingConfig(model_name=model_name)
    config.BATCH_SIZE = 64
    
    if fast:
        config.EPOCHS = 2
        config.BATCH_SIZE = 64
    else:
        config.EPOCHS = epochs
        if batch_size:
            config.BATCH_SIZE = batch_size
    
    # Get model-specific config
    model_configs = {
        'resnet50': {'batch_size': 32, 'learning_rate': 0.0001},
        'efficientnet': {'batch_size': 32, 'learning_rate': 0.0001},
        'baseline_cnn': {'batch_size': 64, 'learning_rate': 0.001}
    }
    
    if model_name in model_configs:
        config.LEARNING_RATE = model_configs[model_name]['learning_rate']
    
    # Create dataloaders
    print("\n📂 Loading datasets...")
    train_loader, test_loader, val_loader = get_dataloaders(
        batch_size=config.BATCH_SIZE,
        cifake_root=config.CIFAKE_ROOT,
        tiny_root=config.TINY_GENIMAGE_ROOT,
        image_size=config.IMAGE_SIZE,
        balance_strategy=config.BALANCE_STRATEGY,
        num_workers=2
    )
    
    # Create trainer
    trainer = Trainer(config, model_name)
    
    # Train
    history = trainer.train(train_loader, val_loader, test_loader)
    
    # Plot
    trainer.plot_training_history()
    
    return trainer, history


def train_all_models(epochs=20, fast=False):
    """
    Train all three models sequentially
    """
    models = ['baseline_cnn', 'resnet50', 'efficientnet']
    results = {}
    
    print("\n" + "="*70)
    print("🎯 TRAINING ALL MODELS")
    print("="*70)
    
    for idx, model_name in enumerate(models):
        print("\n" + "="*70)
        print(f"📊 Model {idx+1}/{len(models)}: {model_name.upper()}")
        print("="*70)
        
        trainer, history = train_model(model_name, epochs=epochs, fast=fast)
        
        # Get best accuracy from history
        best_acc = max(history['val_acc']) if history['val_acc'] else 0
        
        results[model_name] = {
            'best_accuracy': best_acc,
            'trainer': trainer,
            'checkpoint_path': f"ai_model/checkpoints/{model_name}/best_model.pth",
            'history': history
        }
    
    # Print comparison
    print("\n" + "="*70)
    print("📊 MODEL COMPARISON RESULTS")
    print("="*70)
    print(f"{'Model':<20} {'Best Accuracy':<20}")
    print("-"*40)
    for model_name, result in results.items():
        print(f"{model_name:<20} {result['best_accuracy']:.2f}%")
    print("="*70)
    
    return results

def train_two_phase(model_name):
    print("\n" + "="*60)
    print(f"🚀 TWO-PHASE TRAINING: {model_name.upper()}")
    print("="*60)

    # ------------------------
    # PHASE 1: Frozen Backbone
    # ------------------------
    print("\n🔥 Phase 1: Training classifier (FAST)")
    
    config = TrainingConfig(model_name=model_name)
    config.MODEL_NAME = model_name
    config.FREEZE_BACKBONE = True
    config.EPOCHS = 3
    config.BATCH_SIZE = 64

    # Load data
    train_loader, test_loader, val_loader = get_dataloaders(
        batch_size=config.BATCH_SIZE,
        cifake_root=config.CIFAKE_ROOT,
        tiny_root=config.TINY_GENIMAGE_ROOT,
        image_size=config.IMAGE_SIZE,
        balance_strategy=config.BALANCE_STRATEGY,
        num_workers=2
    )

    trainer1 = Trainer(config, model_name)
    trainer1.train(train_loader, val_loader, test_loader)

    # ------------------------
    # PHASE 2: Fine-tuning
    # ------------------------
    print("\n🚀 Phase 2: Fine-tuning full model")

    config2 = TrainingConfig(model_name=model_name)
    config2.MODEL_NAME = model_name
    config2.FREEZE_BACKBONE = False
    config2.EPOCHS = 5
    config2.LEARNING_RATE = 0.00005
    config2.BATCH_SIZE = 64

    trainer2 = Trainer(config2, model_name)

    # load weights from phase 1
    trainer2.model.load_state_dict(trainer1.model.state_dict())

    trainer2.train(train_loader, val_loader, test_loader)

    return trainer2

def main():
    parser = argparse.ArgumentParser(description='Train fake image detection models')
    parser.add_argument('--model', type=str, default='resnet50',
                        choices=['resnet50', 'efficientnet', 'baseline_cnn', 'all'],
                        help='Model to train')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--fast', action='store_true', help='Fast training for testing')
    
    args = parser.parse_args()
    
    if args.model == 'all':
        train_all_models(epochs=args.epochs, fast=args.fast)
    else:
        train_model(
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            fast=args.fast
        )


if __name__ == "__main__":
    main()