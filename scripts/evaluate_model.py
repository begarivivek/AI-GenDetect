"""
Model Evaluation Script - FIXED VERSION
Generates confusion matrix, metrics, and visualizations from trained model
"""

import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader
import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.inference.model_loader import ModelLoader
from ai_model.datasets.cifake_loader import CIFAKE_Dataset
from ai_model.datasets.tiny_genimage_loader import TinyGenImage_Dataset
from ai_model.utils.transforms import get_inference_transform

class ModelEvaluator:
    def __init__(self, model_path, device=None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 Using device: {self.device}")
        
        # Load model
        self.loader = ModelLoader(model_path, self.device)
        self.model = self.loader.load_model()
        self.model.eval()
        
        # Class mapping
        self.class_names = ['REAL', 'FAKE']
        self.transform = get_inference_transform()
        
    def evaluate_cifake(self, batch_size=64):
        """Evaluate on CIFAKE test set only (not training)"""
        print("\n" + "="*60)
        print("EVALUATING ON CIFAKE TEST SET")
        print("="*60)
        
        # Load ONLY test dataset
        cifake_root = 'C:/datasets/cifake'
        test_dataset = CIFAKE_Dataset(
            root_dir=cifake_root,
            split='test',
            transform=self.transform
        )
        
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch_idx, (images, labels, _) in enumerate(test_loader):
                if batch_idx % 10 == 0:
                    print(f"  Processing batch {batch_idx+1}/{len(test_loader)}")
                
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                logits, probabilities, _ = self.model(images)
                preds = torch.argmax(probabilities, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        return self._compute_metrics(all_labels, all_preds, "CIFAKE")
    
    def evaluate_tiny_genimage(self, batch_size=64):
        """Evaluate on Tiny GenImage validation set (per generator)"""
        print("\n" + "="*60)
        print("EVALUATING ON TINY GENIMAGE VALIDATION SET")
        print("="*60)
        
        # Load Tiny GenImage validation set
        tiny_root = 'C:/datasets/tiny-genimage'
        val_dataset = TinyGenImage_Dataset(
            root_dir=tiny_root,
            split='val',
            transform=self.transform
        )
        
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Track per-generator results
        generator_names = ['adm', 'biggan', 'midjourney', 'vqdm', 'wukong']
        generator_results = {name: {'correct': 0, 'total': 0} for name in generator_names}
        
        all_preds = []
        all_labels = []
        all_generators = []
        
        with torch.no_grad():
            for batch_idx, (images, labels, generators, _) in enumerate(val_loader):
                if batch_idx % 5 == 0:
                    print(f"  Processing batch {batch_idx+1}/{len(val_loader)}")
                
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                logits, probabilities, _ = self.model(images)
                preds = torch.argmax(probabilities, dim=1)
                
                # Store for overall metrics
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_generators.extend(generators.cpu().numpy())
                
                # Per-generator accuracy
                for i, gen_idx in enumerate(generators):
                    gen_name = generator_names[gen_idx]
                    generator_results[gen_name]['total'] += 1
                    if preds[i] == labels[i]:
                        generator_results[gen_name]['correct'] += 1
        
        # Calculate per-generator accuracy
        per_gen_acc = {}
        for gen_name, results in generator_results.items():
            if results['total'] > 0:
                acc = (results['correct'] / results['total']) * 100
                per_gen_acc[gen_name] = acc
                print(f"  {gen_name}: {acc:.2f}% ({results['correct']}/{results['total']})")
        
        # Overall metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_generators = np.array(all_generators)
        
        overall_metrics = self._compute_metrics(all_labels, all_preds, "Tiny GenImage")
        
        return overall_metrics, per_gen_acc, (all_labels, all_preds, all_generators)
    
    def _compute_metrics(self, y_true, y_pred, dataset_name):
        """Compute all classification metrics"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred) * 100
        precision = precision_score(y_true, y_pred, average='binary')
        recall = recall_score(y_true, y_pred, average='binary')
        f1 = f1_score(y_true, y_pred, average='binary')
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Specificity
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'specificity': specificity,
            'confusion_matrix': cm,
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp),
            'total': len(y_true)
        }
        
        print(f"\n📊 {dataset_name} Results:")
        print(f"  Accuracy: {accuracy:.2f}%")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  Specificity: {specificity:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"    REAL→REAL (TN): {tn}")
        print(f"    REAL→FAKE (FP): {fp}")
        print(f"    FAKE→REAL (FN): {fn}")
        print(f"    FAKE→FAKE (TP): {tp}")
        
        return metrics
    
    def plot_confusion_matrix(self, cm, class_names, save_path=None):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        
        # Calculate percentages
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        # Plot
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Count'}, annot_kws={'size': 14})
        
        # Add percentages in smaller font
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.gca().text(j+0.5, i+0.65, f'({cm_percent[i, j]:.1f}%)', 
                             ha='center', va='center', fontsize=11, color='gray')
        
        plt.title('Confusion Matrix - CIFAKE Test Set', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Confusion matrix saved to: {save_path}")
        
        plt.show()
    
    def plot_per_generator_accuracy(self, per_gen_acc, save_path=None):
        """Plot per-generator accuracy bar chart"""
        plt.figure(figsize=(12, 7))
        
        generators = list(per_gen_acc.keys())
        accuracies = list(per_gen_acc.values())
        
        # Color bars
        colors = ['#2ecc71' if acc >= 92 else '#f39c12' if acc >= 90 else '#e74c3c' 
                 for acc in accuracies]
        
        bars = plt.bar(generators, accuracies, color=colors, edgecolor='black', linewidth=1, width=0.6)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{acc:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        avg_acc = np.mean(list(per_gen_acc.values()))
        plt.axhline(y=avg_acc, color='blue', linestyle='--', linewidth=2, 
                   label=f'Average: {avg_acc:.1f}%')
        
        plt.title('Per-Generator Accuracy on Tiny GenImage', fontsize=16, fontweight='bold')
        plt.xlabel('Generator', fontsize=14)
        plt.ylabel('Accuracy (%)', fontsize=14)
        plt.ylim(85, 100)
        plt.legend(fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Per-generator chart saved to: {save_path}")
        
        plt.show()
    
    def generate_report(self):
        """Generate complete evaluation report"""
        print("\n" + "="*60)
        print("📋 COMPLETE EVALUATION REPORT")
        print("="*60)
        
        # Create output directory
        os.makedirs("evaluation_results", exist_ok=True)
        print("✅ Output directory: evaluation_results/")
        
        # Evaluate on CIFAKE
        cifake_metrics = self.evaluate_cifake()
        
        # Evaluate on Tiny GenImage
        gen_metrics, per_gen_acc, _ = self.evaluate_tiny_genimage()
        
        # Save confusion matrix plot
        self.plot_confusion_matrix(
            cifake_metrics['confusion_matrix'], 
            self.class_names,
            save_path="evaluation_results/confusion_matrix.png"
        )
        
        # Save per-generator plot
        self.plot_per_generator_accuracy(
            per_gen_acc,
            save_path="evaluation_results/per_generator_accuracy.png"
        )
        
        # Create summary table
        print("\n" + "="*60)
        print("📊 SUMMARY TABLE")
        print("="*60)
        
        summary_data = {
            'Metric': ['Accuracy (%)', 'Precision', 'Recall', 'F1-Score', 'Specificity'],
            'CIFAKE': [
                f"{cifake_metrics['accuracy']:.2f}",
                f"{cifake_metrics['precision']:.4f}",
                f"{cifake_metrics['recall']:.4f}",
                f"{cifake_metrics['f1_score']:.4f}",
                f"{cifake_metrics['specificity']:.4f}"
            ],
            'Tiny GenImage': [
                f"{gen_metrics['accuracy']:.2f}",
                f"{gen_metrics['precision']:.4f}",
                f"{gen_metrics['recall']:.4f}",
                f"{gen_metrics['f1_score']:.4f}",
                f"{gen_metrics['specificity']:.4f}"
            ]
        }
        
        df = pd.DataFrame(summary_data)
        print(df.to_string(index=False))
        
        # Save to CSV
        df.to_csv("evaluation_results/summary_metrics.csv", index=False)
        print("\n✅ Summary saved to evaluation_results/summary_metrics.csv")
        
        # Save per-generator accuracy to CSV
        gen_df = pd.DataFrame(list(per_gen_acc.items()), columns=['Generator', 'Accuracy (%)'])
        gen_df.to_csv("evaluation_results/per_generator_accuracy.csv", index=False)
        print("✅ Per-generator accuracy saved to evaluation_results/per_generator_accuracy.csv")
        
        return cifake_metrics, gen_metrics, per_gen_acc

def main():
    # Path to your trained model
    model_path = "ai_model/checkpoints/best_model.pth"
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please ensure best_model.pth is in the checkpoints folder")
        return
    
    # Create evaluator
    evaluator = ModelEvaluator(model_path)
    
    # Generate complete report
    cifake_metrics, gen_metrics, per_gen_acc = evaluator.generate_report()
    
    print("\n" + "="*60)
    print("✅ EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\n📁 Results saved in: evaluation_results/")
    print("   - confusion_matrix.png")
    print("   - per_generator_accuracy.png")
    print("   - summary_metrics.csv")
    print("   - per_generator_accuracy.csv")

if __name__ == "__main__":
    main()