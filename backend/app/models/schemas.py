"""
Pydantic models for request/response validation
"""

from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List, Dict

class PredictionRequest(BaseModel):
    """Request model for prediction"""
    image_base64: Optional[str] = None

class PredictionResponse(BaseModel):
    """Response model for prediction"""
    prediction: str  # "FAKE" or "REAL"
    confidence: float
    class_probabilities: Dict[str, float]
    heatmap_path: Optional[str] = None
    processing_time_ms: float
    model_version: str = "resnet50_v1"
    filename: Optional[str] = None

class PredictionHistory(BaseModel):
    """Model for prediction history"""
    id: int
    filename: str
    prediction: str
    confidence: float
    timestamp: datetime
    image_path: str
    heatmap_path: Optional[str] = None
    model_version: Optional[str] = None
    processing_time_ms: Optional[float] = None
    
class DashboardStats(BaseModel):
    """Dashboard statistics"""
    total_predictions: int
    fake_count: int
    real_count: int
    avg_confidence: float
    recent_predictions: List[PredictionHistory]