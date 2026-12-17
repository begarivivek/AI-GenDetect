"""
Advanced Analytics API endpoints
Provides deep insights into model performance
"""

from fastapi import APIRouter, HTTPException, Query
from typing import Optional, List
from datetime import datetime, timedelta
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
import json
import os
import sqlite3

router = APIRouter()

# Database path
BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../..")
)
DB_PATH = os.path.join(BASE_DIR, "database", "cifake.db")


def get_predictions_from_db(days: int = None, generator: str = None, model_name: str = None):
    """
    Get predictions from database for analytics
    
    Args:
        days: Number of days to look back
        generator: Filter by generator (adm, biggan, etc.)
        model_name: Filter by model (baseline_cnn, resnet50, efficientnet)
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    query = "SELECT * FROM predictions WHERE 1=1"
    params = []
    
    if days:
        query += " AND timestamp >= datetime('now', ?)"
        params.append(f'-{days} days')
    
    if model_name:
        query += " AND model_version LIKE ?"
        # model_version stored as "efficientnet_v1", "resnet50_v1", etc.
        params.append(f'{model_name}%')
    
    query += " ORDER BY timestamp DESC"
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    
    predictions = []
    for row in rows:
        pred = dict(row)
        # Parse class probabilities if stored as JSON
        if pred.get('class_probabilities'):
            try:
                pred['class_probabilities'] = json.loads(pred['class_probabilities'])
            except:
                pred['class_probabilities'] = {}
        
        # Determine generator from filename (simple heuristic)
        filename = pred.get('filename', '').lower()
        if 'adm' in filename:
            pred['generator'] = 'adm'
        elif 'biggan' in filename:
            pred['generator'] = 'biggan'
        elif 'midjourney' in filename:
            pred['generator'] = 'midjourney'
        elif 'vqdm' in filename:
            pred['generator'] = 'vqdm'
        elif 'wukong' in filename:
            pred['generator'] = 'wukong'
        else:
            pred['generator'] = 'unknown'
        
        predictions.append(pred)
    
    return predictions


@router.get("/confusion-matrix")
async def get_confusion_matrix(
    days: int = 30,
    generator: str = None,
    model_name: str = None
):
    """
    Get confusion matrix data from actual predictions
    """
    predictions = get_predictions_from_db(days, generator, model_name)
    
    if not predictions:
        return {
            "matrix": [[0, 0], [0, 0]],
            "labels": ["REAL", "FAKE"],
            "total": 0,
            "metrics": {
                "accuracy": 0,
                "precision": 0,
                "recall": 0,
                "specificity": 0,
                "f1_score": 0
            }
        }
    
    # Extract true and predicted labels
    y_true = [0 if p['prediction'] == 'REAL' else 1 for p in predictions]
    y_pred = [0 if p['prediction'] == 'REAL' else 1 for p in predictions]
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Handle case where only one class appears
    if cm.shape == (1, 1):
        if y_true[0] == 0:
            cm = [[cm[0][0], 0], [0, 0]]
        else:
            cm = [[0, 0], [0, cm[0][0]]]
    elif cm.shape == (2, 1):
        cm = [[cm[0][0], 0], [cm[1][0], 0]]
    elif cm.shape == (1, 2):
        cm = [[cm[0][0], cm[0][1]], [0, 0]]
    
    if isinstance(cm, list):
        tn, fp, fn, tp = 0, 0, 0, 0
    else:
        tn, fp, fn, tp = cm.ravel()
    total = tp + tn + fp + fn
    
    # Calculate metrics
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    if isinstance(cm, list):
        matrix = cm
    else:
        matrix = cm.tolist()
    return {
        "matrix": [[int(x) for x in row] for row in matrix],
        "labels": ["REAL", "FAKE"],
        "total": int(total),
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "specificity": round(specificity, 4),
            "f1_score": round(f1, 4)
        }
    }


@router.get("/roc-curve")
async def get_roc_curve(
    days: int = 30,
    model_name: str = None
):
    """
    Get ROC curve data from predictions
    """
    predictions = get_predictions_from_db(days, None, model_name)
    
    if not predictions or len(predictions) < 2:
        return {"fpr": [0, 1], "tpr": [0, 1], "auc": 0.5}
    
    # Extract true labels and confidence scores
    y_true = [1 if p['prediction'] == 'FAKE' else 0 for p in predictions]
    y_score = [p['confidence'] for p in predictions]
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    
    # Sample points for smoother curve
    if len(fpr) > 100:
        indices = np.linspace(0, len(fpr) - 1, 100, dtype=int)
        fpr = fpr[indices].tolist()
        tpr = tpr[indices].tolist()
    else:
        fpr = fpr.tolist()
        tpr = tpr.tolist()
    
    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc": round(roc_auc, 4)
    }


@router.get("/performance-over-time")
async def get_performance_over_time(
    days: int = Query(30, description="Number of days to analyze"),
    interval: str = Query("day", description="Interval: day, week, month"),
    model_name: str = None
):
    """
    Get model performance metrics over time
    """
    predictions = get_predictions_from_db(days, None, model_name)
    
    if not predictions:
        return {"timestamps": [], "metrics": []}
    
    # Group by date
    from collections import defaultdict
    
    date_metrics = defaultdict(lambda: {
        'total': 0,
        'correct': 0,
        'total_confidence': 0
    })
    
    for pred in predictions:
        try:
            timestamp = datetime.fromisoformat(pred['timestamp'])
        except:
            timestamp = datetime.strptime(pred['timestamp'], "%Y-%m-%d %H:%M:%S")
        
        if interval == "day":
            date_key = timestamp.strftime("%Y-%m-%d")
        elif interval == "week":
            date_key = timestamp.strftime("%Y-W%W")
        else:
            date_key = timestamp.strftime("%Y-%m")
        
        is_correct = pred['prediction'] == ('FAKE' if pred.get('prediction_code', 1) == 1 else 'REAL')
        
        date_metrics[date_key]['total'] += 1
        date_metrics[date_key]['total_confidence'] += pred['confidence']
        
        if is_correct:
            date_metrics[date_key]['correct'] += 1
    
    # Sort by date
    sorted_dates = sorted(date_metrics.keys())
    
    results = []
    for date in sorted_dates:
        metrics = date_metrics[date]
        results.append({
            "date": date,
            "total_predictions": metrics['total'],
            "accuracy": round((metrics['correct'] / metrics['total'] * 100), 2) if metrics['total'] > 0 else 0,
            "avg_confidence": round(metrics['total_confidence'] / metrics['total'], 4) if metrics['total'] > 0 else 0
        })
    
    return results


@router.get("/summary")
async def get_analytics_summary(
    days: int = Query(30, description="Number of days to analyze"),
    model_name: str = None
):
    """
    Get comprehensive analytics summary
    """
    confusion = await get_confusion_matrix(days, None, model_name)
    roc = await get_roc_curve(days, model_name)
    confidence_dist = await get_confidence_distribution(days=days, model_name=model_name)
    
    return {
        "period_days": days,
        "confusion_matrix": confusion,
        "roc_curve": roc,
        "confidence_distribution": confidence_dist,
        "summary": {
            "total_predictions": confusion['total'],
            "overall_accuracy": confusion['metrics']['accuracy'],
            "auc_score": roc['auc'],
            "avg_confidence": confidence_dist['statistics'].get('mean_confidence', 0)
        }
    }


@router.get("/confidence-distribution")
async def get_confidence_distribution(
    days: int = 30,
    bins: int = 20,
    model_name: str = None
):
    """
    Get confidence score distribution
    """
    predictions = get_predictions_from_db(days, None, model_name)
    
    if not predictions:
        return {"bins": [], "all": [], "fake": [], "real": [], "statistics": {}}
    
    # Extract confidence scores
    confidences = [p['confidence'] for p in predictions]
    fake_confidences = [p['confidence'] for p in predictions if p['prediction'] == 'FAKE']
    real_confidences = [p['confidence'] for p in predictions if p['prediction'] == 'REAL']
    
    # Create histogram bins
    bin_edges = np.linspace(0, 1, bins + 1)
    bin_centers = ((bin_edges[:-1] + bin_edges[1:]) / 2).tolist()
    
    # Calculate histograms
    hist_all, _ = np.histogram(confidences, bins=bin_edges)
    hist_fake, _ = np.histogram(fake_confidences, bins=bin_edges)
    hist_real, _ = np.histogram(real_confidences, bins=bin_edges)
    
    return {
        "bins": bin_centers,
        "all": hist_all.tolist(),
        "fake": hist_fake.tolist(),
        "real": hist_real.tolist(),
        "statistics": {
            "mean_confidence": round(np.mean(confidences), 4) if confidences else 0,
            "median_confidence": round(np.median(confidences), 4) if confidences else 0,
            "std_confidence": round(np.std(confidences), 4) if confidences else 0,
            "min_confidence": round(min(confidences), 4) if confidences else 0,
            "max_confidence": round(max(confidences), 4) if confidences else 0
        }
    }


@router.get("/per-generator")
async def get_per_generator_accuracy(
    days: int = 30,
    model_name: str = None
):
    """
    Get accuracy metrics per AI generator
    """
    predictions = get_predictions_from_db(days, None, model_name)
    
    # Group by generator
    generators = {}
    for pred in predictions:
        gen = pred.get('generator', 'unknown')
        if gen not in generators:
            generators[gen] = {
                'total': 0,
                'correct': 0,
                'fake_count': 0,
                'real_count': 0
            }
        
        generators[gen]['total'] += 1
        
        is_correct = pred['prediction'] == ('FAKE' if pred.get('prediction_code', 1) == 1 else 'REAL')
        if is_correct:
            generators[gen]['correct'] += 1
        
        if pred['prediction'] == 'FAKE':
            generators[gen]['fake_count'] += 1
        else:
            generators[gen]['real_count'] += 1
    
    # Format results
    results = []
    for gen, data in generators.items():
        results.append({
            "generator": gen,
            "total": data['total'],
            "accuracy": round((data['correct'] / data['total'] * 100), 2) if data['total'] > 0 else 0,
            "fake_count": data['fake_count'],
            "real_count": data['real_count']
        })
    
    return sorted(results, key=lambda x: x['accuracy'], reverse=True)


@router.get("/insights")
async def get_model_insights(
    days: int = Query(30, description="Number of days to analyze"),
    model_name: str = None
):
    """
    Generate AI-powered insights about model performance
    """
    summary = await get_analytics_summary(days, model_name)
    
    insights = []
    
    # Overall performance
    accuracy = summary['summary']['overall_accuracy']
    if accuracy > 0.95:
        insights.append(f"✅ Excellent performance: {accuracy*100:.1f}% accuracy")
    elif accuracy > 0.85:
        insights.append(f"📈 Good performance: {accuracy*100:.1f}% accuracy")
    else:
        insights.append(f"⚠️ Performance could be improved: {accuracy*100:.1f}% accuracy")
    
    # AUC insight
    auc_score = summary['summary']['auc_score']
    if auc_score > 0.98:
        insights.append(f"🏆 Excellent discrimination (AUC: {auc_score:.4f})")
    elif auc_score > 0.95:
        insights.append(f"👍 Good discrimination (AUC: {auc_score:.4f})")
    
    # Confidence insight
    avg_conf = summary['confidence_distribution']['statistics']['mean_confidence']
    if avg_conf > 0.9:
        insights.append(f"💪 High confidence predictions (avg: {avg_conf*100:.1f}%)")
    
    return {
        "insights": insights,
        "generated_at": datetime.now().isoformat(),
        "data_period_days": days
    }