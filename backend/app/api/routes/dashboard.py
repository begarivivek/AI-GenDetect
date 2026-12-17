"""
Dashboard API endpoints with database integration
"""
from backend.app.core import pydantic_fix
from fastapi import APIRouter, Query
from datetime import datetime, timedelta
from typing import Optional

from backend.app.database.connection import db_manager
from backend.app.models.schemas import DashboardStats, PredictionHistory

router = APIRouter()

@router.get("/stats", response_model=DashboardStats)
async def get_dashboard_stats(
    days: int = Query(7, description="Number of days to analyze"),
    model_name: str = Query(None, description="Filter by model name")
):
    """
    Get dashboard statistics filtered by model
    """
    # Get stats from database with model filter
    stats = db_manager.get_stats(days, model_name)
    
    # Get recent predictions for display (filtered by model)
    recent = db_manager.get_recent_predictions(5, model_name)
    
    # Convert to schema format
    recent_predictions = []
    for pred in recent:
        recent_predictions.append(PredictionHistory(
            id=pred['id'],
            filename=pred['filename'],
            prediction=pred['prediction'],
            confidence=pred['confidence'],
            timestamp=datetime.fromisoformat(pred['timestamp']),
            image_path=pred['image_path'],
            heatmap_path=pred['heatmap_path']
        ))
    
    return DashboardStats(
        total_predictions=stats['total_predictions'],
        fake_count=stats['fake_count'],
        real_count=stats['real_count'],
        avg_confidence=stats['avg_confidence'],
        recent_predictions=recent_predictions
    )

@router.get("/trends")
async def get_trends(
    days: int = Query(7, description="Number of days for trend analysis"),
    interval: str = Query("day", description="Interval: day, week, month"),
    model_name: str = Query(None, description="Filter by model name")
):
    """
    Get prediction trends over time with REAL/FAKE breakdown
    """
    stats = db_manager.get_stats(days, model_name)
    return {
        "trends": stats['trends'],
        "period_days": days,
        "interval": interval
    }

@router.get("/performance")
async def get_performance_metrics():
    """
    Get model performance metrics
    """
    # These would come from your model evaluation
    return {
        "cifake_accuracy": 97.22,
        "generalization_accuracy": 91.70,
        "precision": 0.9565,
        "recall": 0.9880,
        "f1_score": 0.9720,
        "model_version": "resnet50_v1",
        "last_updated": "2026-02-21"
    }

@router.get("/daily/{date}")
async def get_daily_stats(date: str):
    """
    Get statistics for a specific date (YYYY-MM-DD)
    """
    try:
        target_date = datetime.strptime(date, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD")
    
    # You can implement detailed daily stats here
    return {
        "date": date,
        "message": "Daily stats endpoint - to be implemented"
    }