"""
Extract training history from saved model checkpoints
"""

import os
import json
import torch

# Define models and their checkpoint paths
models = {
    "baseline_cnn": "ai_model/checkpoints/baseline_cnn/best_model.pth",
    "resnet50": "ai_model/checkpoints/resnet50/best_model.pth",
    "efficientnet": "ai_model/checkpoints/efficientnet/best_model.pth"
}

output_dir = "ai_model/checkpoints"
os.makedirs(output_dir, exist_ok=True)

for model_name, checkpoint_path in models.items():
    if os.path.exists(checkpoint_path):
        print(f"Extracting history from {model_name}...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if 'history' in checkpoint:
            history = checkpoint['history']
            
            # Extract relevant data
            training_data = {
                "train_loss": history.get('train_loss', []),
                "val_loss": history.get('val_loss', []),
                "train_acc": history.get('train_acc', []),
                "val_acc": history.get('val_acc', [])
            }
            
            # Save to JSON file
            output_file = os.path.join(output_dir, f"{model_name}_training_history.json")
            with open(output_file, 'w') as f:
                json.dump(training_data, f, indent=2)
            
            print(f"  ✅ Saved to {output_file}")
            print(f"     Epochs: {len(training_data['train_loss'])}")
        else:
            print(f"  ⚠️ No history found in checkpoint")
    else:
        print(f"❌ Checkpoint not found: {checkpoint_path}")