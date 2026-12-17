"""
Test script for Tiny GenImage dataset loader
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.datasets.tiny_genimage_loader import test_dataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

def analyze_generators(dataset):

    from collections import Counter

    generator_counts = Counter(dataset.generator_labels)

    generator_names = ['adm', 'biggan', 'midjourney', 'vqdm', 'wukong']

    print("\nDistribution across generators:")
    print("-" * 40)

    for gen_idx, count in generator_counts.items():
        print(f"  {generator_names[gen_idx]}: {count} images")

def visualize_samples(dataloader, num_samples=4):
    """Visualize samples from different generators"""
    
    images, labels, generators, paths = next(iter(dataloader))
    generator_names = ['adm', 'biggan', 'midjourney', 'vqdm', 'wukong']
    
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 4))
    
    for i in range(num_samples):
        img = images[i].numpy().transpose(1, 2, 0)
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        axes[i].imshow(img)
        label_text = f"{'FAKE' if labels[i] == 1 else 'REAL'}"
        gen_text = generator_names[generators[i]]
        axes[i].set_title(f"{label_text}\n{gen_text}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    print("=" * 60)
    print("TESTING TINY GENIMAGE DATASET LOADER")
    print("=" * 60)
    
    # Run the test
    train_dataset, val_dataset = test_dataset()
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Analyze generator distribution
    analyze_generators(train_dataset)
    
    # Check a batch
    print("\n" + "=" * 60)
    print("CHECKING BATCH")
    print("=" * 60)
    
    images, labels, generators, paths = next(iter(train_loader))
    print(f"Batch images shape: {images.shape}")
    print(f"Batch labels: {labels}")
    print(f"Batch generators: {generators}")
    
    # Verify first image exists
    print(f"\nFirst image path: {paths[0]}")
    print(f"File exists: {os.path.exists(paths[0])}")
    
    # Optional: Visualize (uncomment to see images)
    # visualize_samples(train_loader)
    
    print("\n✅ Tiny GenImage dataset loader test completed!")

if __name__ == "__main__":
    main()