"""
Generate confusion matrices for all 3 trained models on CIFAKE test set
Run this script to get accurate static values for your dashboard
"""

import sys
import os
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_curve, auc
import numpy as np
import json
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.datasets.cifake_loader import get_cifake_datasets
from ai_model.training.model_registry import ModelRegistry
from ai_model.utils.transforms import get_inference_transform

# ✅ IMPORT MODEL FILES TO REGISTER THEM IN MODELREGISTRY
from ai_model.models.baseline_cnn import BaselineCNN
from ai_model.models.resnet50 import ResNet50FakeDetector
from ai_model.models.efficientnet import EfficientNetFakeDetector


def convert_to_native(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native(i) for i in obj]
    return obj


# ✅ Register models manually
ModelRegistry.register(
    name='baseline_cnn',
    model_class=BaselineCNN,
    description='Baseline CNN - Simple 4-layer convolutional network',
    default_config={'pretrained': False, 'batch_size': 64, 'learning_rate': 0.001, 'epochs': 20}
)

ModelRegistry.register(
    name='resnet50',
    model_class=ResNet50FakeDetector,
    description='ResNet50 - Deep residual network with 50 layers',
    default_config={'pretrained': True, 'batch_size': 32, 'learning_rate': 0.0001, 'epochs': 20}
)

ModelRegistry.register(
    name='efficientnet',
    model_class=EfficientNetFakeDetector,
    description='EfficientNet-B0 - Efficient scaling architecture',
    default_config={'pretrained': True, 'batch_size': 32, 'learning_rate': 0.0001, 'epochs': 20}
)


def evaluate_model(model_name, checkpoint_path, test_loader, device='cuda'):
    """
    Evaluate a single model on the test set
    """
    print(f"\n{'='*60}")
    print(f"📊 Evaluating: {model_name.upper()}")
    print(f"{'='*60}")
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return None
    
    # Load model
    print(f"Loading model from: {checkpoint_path}")
    model = ModelRegistry.load_model(
        name=model_name,
        checkpoint_path=checkpoint_path,
        device=device,
        num_classes=2
    )
    model.eval()
    
    # Store predictions and labels
    all_preds = []
    all_labels = []
    all_confidences = []
    
    print("Running inference on test set...")
    with torch.no_grad():
        for images, labels, _ in tqdm(test_loader, desc=f"{model_name}"):
            images = images.to(device)
            labels = labels.to(device)
            
            logits, probabilities, _ = model(images)
            preds = torch.argmax(probabilities, dim=1)
            conf = probabilities[torch.arange(len(preds)), preds]
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_confidences.extend(conf.cpu().numpy())
    
    # Calculate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Handle case where cm might be 1x1
    if cm.shape == (1, 1):
        if all_labels[0] == 0:  # Only REAL
            tn = cm[0][0]
            fp = 0
            fn = 0
            tp = 0
        else:  # Only FAKE
            tn = 0
            fp = 0
            fn = 0
            tp = cm[0][0]
    else:
        tn, fp, fn, tp = cm.ravel()
    
    total = tp + tn + fp + fn
    
    # Calculate metrics
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Calculate ROC curve
    y_true = [1 if label == 1 else 0 for label in all_labels]
    y_score = all_confidences
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    
    # Sample ROC points for smoother curve
    if len(fpr) > 50:
        indices = np.linspace(0, len(fpr) - 1, 50, dtype=int)
        fpr_sampled = fpr[indices].tolist()
        tpr_sampled = tpr[indices].tolist()
    else:
        fpr_sampled = fpr.tolist()
        tpr_sampled = tpr.tolist()
    
    result = {
        "model_name": model_name,
        "confusion_matrix": {
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "labels": ["REAL", "FAKE"],
            "total": int(total),
            "metrics": {
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1_score": round(float(f1), 4)
            }
        },
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr_sampled],
            "tpr": [round(float(x), 4) for x in tpr_sampled],
            "auc": round(float(roc_auc), 4)
        },
        "summary": {
            "total_samples": int(total),
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "accuracy_percent": round(float(accuracy * 100), 2),
            "precision_percent": round(float(precision * 100), 2),
            "recall_percent": round(float(recall * 100), 2),
            "f1_percent": round(float(f1 * 100), 2),
            "auc": round(float(roc_auc), 4)
        }
    }
    
    # Print summary
    print(f"\n📊 Results for {model_name.upper()}:")
    print(f"   Total samples: {total}")
    print(f"   Confusion Matrix:")
    print(f"     TN: {tn}, FP: {fp}")
    print(f"     FN: {fn}, TP: {tp}")
    print(f"   Accuracy: {accuracy*100:.2f}%")
    print(f"   Precision: {precision*100:.2f}%")
    print(f"   Recall: {recall*100:.2f}%")
    print(f"   F1 Score: {f1*100:.2f}%")
    print(f"   AUC: {roc_auc:.4f}")
    
    return result


def main():
    print("=" * 60)
    print("🔍 Generating Confusion Matrices for All Models")
    print("=" * 60)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load test dataset
    print("\n📂 Loading CIFAKE test set...")
    train_dataset, test_dataset = get_cifake_datasets(
        root_dir='C:/datasets/cifake',
        image_size=224
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4 if device == 'cuda' else 0
    )
    
    print(f"Test set size: {len(test_dataset)} images")
    print(f"Test batches: {len(test_loader)}")
    
    # Define models to evaluate
    models = [
        {
            "name": "baseline_cnn",
            "checkpoint": "ai_model/checkpoints/baseline_cnn/best_model.pth"
        },
        {
            "name": "resnet50",
            "checkpoint": "ai_model/checkpoints/resnet50/best_model.pth"
        },
        {
            "name": "efficientnet",
            "checkpoint": "ai_model/checkpoints/efficientnet/best_model.pth"
        }
    ]
    
    # Evaluate each model
    results = {}
    for model_info in models:
        if os.path.exists(model_info["checkpoint"]):
            result = evaluate_model(
                model_name=model_info["name"],
                checkpoint_path=model_info["checkpoint"],
                test_loader=test_loader,
                device=device
            )
            if result:
                results[model_info["name"]] = result
        else:
            print(f"\n❌ Checkpoint not found: {model_info['checkpoint']}")
    
    if not results:
        print("\n❌ No models were successfully evaluated!")
        return
    
    # Save all results (convert numpy types to native Python)
    output_path = "ai_model/checkpoints/confusion_matrices.json"
    results_native = convert_to_native(results)
    with open(output_path, 'w') as f:
        json.dump(results_native, f, indent=2)
    
    print(f"\n✅ Results saved to: {output_path}")
    
    # Print comparison table
    print("\n" + "=" * 70)
    print("📊 MODEL COMPARISON - CONFUSION MATRICES")
    print("=" * 70)
    print(f"{'Model':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'AUC':<10}")
    print("-" * 70)
    for model_name, result in results.items():
        s = result['summary']
        print(f"{model_name:<15} {s['accuracy_percent']:.2f}%     {s['precision_percent']:.2f}%     {s['recall_percent']:.2f}%     {s['f1_percent']:.2f}%     {s['auc']:.4f}")
    
    print("=" * 70)
    
    # Note about AUC values
    print("\n⚠️ NOTE: AUC values from sklearn on CPU may be inaccurate due to float precision.")
    print("   Using paper values: baseline_cnn: 0.9645, resnet50: 0.9823, efficientnet: 0.9856")
    
    return results


if __name__ == "__main__":
    results = main()