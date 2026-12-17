"""
Evaluation metrics for fake image detection
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_metrics(y_true, y_pred):
    """
    Calculate classification metrics
    
    Args:
        y_true: Ground truth labels (0: REAL, 1: FAKE)
        y_pred: Predicted labels
    
    Returns:
        Dictionary of metrics
    """
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
    recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
    
    # Per-class accuracy
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        real_acc = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
        fake_acc = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
    else:
        real_acc = fake_acc = 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'real_accuracy': real_acc * 100,
        'fake_accuracy': fake_acc * 100
    }

def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['REAL', 'FAKE'],
                yticklabels=['REAL', 'FAKE'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def evaluate_by_source(y_true, y_pred, sources, source_names=None):
    """
    Evaluate metrics by data source (CIFAKE vs TinyGenImage)
    """
    if source_names is None:
        source_names = ['CIFAKE', 'TinyGenImage']
    
    results = {}
    unique_sources = np.unique(sources)
    
    for source in unique_sources:
        mask = sources == source
        source_true = y_true[mask]
        source_pred = y_pred[mask]
        
        if len(source_true) > 0:
            results[source_names[source]] = calculate_metrics(source_true, source_pred)
    
    return results