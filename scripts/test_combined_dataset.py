"""
Test script for combined dataset loader
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.datasets.combined_dataset import test_combined_dataset, get_dataloaders
import matplotlib.pyplot as plt
import numpy as np
import torch

def visualize_batch(dataloader, title="Batch Samples"):
    """Visualize a batch of images with their labels and sources"""
    
    batch = next(iter(dataloader))
    if len(batch) == 4:
        images, labels, sources, additional = batch
    elif len(batch) == 3:
        images, labels, paths = batch
        sources = None
        additional = {'path': paths}
    else:
        raise ValueError("Unexpected batch format")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    source_names = ['CIFAKE', 'TinyGenImage']
    
    for i in range(min(8, len(images))):
        img = images[i].numpy().transpose(1, 2, 0)
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        axes[i].imshow(img)
        label_text = f"{'FAKE' if labels[i] == 1 else 'REAL'}"
        if sources is not None:
            source_text = source_names[sources[i]]
        else:
            source_text = "CIFAKE"

        # Add generator info if available
        gen_text = ""
        if 'generator' in additional:
            gen_id = additional['generator'][i].item()
            if gen_id != -1:
                gen_names = ['adm', 'biggan', 'midjourney', 'vqdm', 'wukong']
                gen_text = f"\nGen: {gen_names[gen_id]}"

        axes[i].set_title(f"{label_text}\n{source_text}{gen_text}")
        axes[i].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def main():
    print("=" * 60)
    print("TESTING COMBINED DATASET")
    print("=" * 60)
    
    # Test the combined dataset
    train_loader, test_loader, val_loader = test_combined_dataset()
    
    # Show dataset statistics
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    
    # Count total samples in train loader
    total_train_samples = 0
    real_count = 0
    fake_count = 0
    cifake_count = 0
    tiny_count = 0
    
    for batch_idx, (images, labels, sources, _) in enumerate(train_loader):
        total_train_samples += len(labels)
        real_count += (labels == 0).sum().item()
        fake_count += (labels == 1).sum().item()
        cifake_count += (sources == 0).sum().item()
        tiny_count += (sources == 1).sum().item()
        
        if batch_idx >= 9:  # Check first 10 batches
            break
    
    print(f"\nAnalyzed {total_train_samples} samples from first 10 batches:")
    print(f"  REAL images: {real_count} ({real_count/total_train_samples*100:.1f}%)")
    print(f"  FAKE images: {fake_count} ({fake_count/total_train_samples*100:.1f}%)")
    print(f"  From CIFAKE: {cifake_count} ({cifake_count/total_train_samples*100:.1f}%)")
    print(f"  From TinyGenImage: {tiny_count} ({tiny_count/total_train_samples*100:.1f}%)")
    
    # Visualize samples from each loader
    print("\n📊 Showing sample batches...")
    visualize_batch(train_loader, "Training Batch (Combined Dataset)")
    visualize_batch(test_loader, "Test Batch (CIFAKE Only)")
    visualize_batch(val_loader, "Validation Batch (Tiny GenImage Only)")
    
    print("\n✅ All tests completed successfully!")

if __name__ == "__main__":
    main()