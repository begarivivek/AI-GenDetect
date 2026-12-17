"""
Test script for CIFAKE dataset loader
Run this to verify the dataset loads correctly
"""

import sys
import os

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.datasets.cifake_loader import test_dataset as load_cifake_test
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

def visualize_samples(dataloader, num_samples=4):
    """Visualize some samples from the dataset"""
    
    # Get a batch
    images, labels, paths = next(iter(dataloader))
    
    # Create figure
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 4))
    
    for i in range(num_samples):
        # Convert tensor to numpy and denormalize
        img = images[i].numpy().transpose(1, 2, 0)
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        # Plot
        axes[i].imshow(img)
        axes[i].set_title(f"{'FAKE' if labels[i] == 1 else 'REAL'}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    print("=" * 60)
    print("TESTING CIFAKE DATASET LOADER")
    print("=" * 60)
    
    # Test the dataset
    train_dataset, test_dataset = load_cifake_test()
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Check a batch
    print("\n" + "=" * 60)
    print("CHECKING BATCH")
    print("=" * 60)
    
    images, labels, paths = next(iter(train_loader))
    print(f"Batch images shape: {images.shape}")
    print(f"Batch labels shape: {labels.shape}")
    print(f"Labels in batch: {labels}")
    
    # Verify paths exist
    print(f"\nFirst image path: {paths[0]}")
    print(f"File exists: {os.path.exists(paths[0])}")
    
    # Optional: Visualize (uncomment if you want to see images)
    # visualize_samples(train_loader)
    
    print("\n✅ CIFAKE dataset loader test completed successfully!")

if __name__ == "__main__":
    main()