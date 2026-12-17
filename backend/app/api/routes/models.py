"""
Model Management API endpoints
List available models, get model info, switch active model
"""

from fastapi import APIRouter, HTTPException
from typing import List, Optional
from pydantic import BaseModel
import os
import json

from ai_model.training.model_registry import ModelRegistry
from backend.app.services.prediction_service import get_prediction_service

# 🔥 FORCE MODEL REGISTRATION
from ai_model.models import resnet50
from ai_model.models import efficientnet
from ai_model.models import baseline_cnn

router = APIRouter()

# Path to comparison results
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))

COMPARISON_PATH = os.path.join(
    BASE_DIR,
    "ai_model",
    "checkpoints",
    "model_comparison.json"
)

_performance_data = {}

if os.path.exists(COMPARISON_PATH):
    with open(COMPARISON_PATH, 'r') as f:
        _performance_data = json.load(f)
        print(f"✅ Loaded performance data for {len(_performance_data)} models")
else:
    print(f"⚠️ Comparison file not found at {COMPARISON_PATH}")


# ==========================
# 📦 SCHEMAS
# ==========================

class ModelInfo(BaseModel):
    name: str
    description: str
    checkpoint_path: Optional[str]
    checkpoint_exists: bool
    accuracy: Optional[float]
    is_active: bool

    class Config:
        protected_namespaces = ()


class SwitchModelRequest(BaseModel):
    model_name: str

    class Config:
        protected_namespaces = ()


class SwitchModelResponse(BaseModel):
    message: str
    active_model: str
    accuracy: float

    class Config:
        protected_namespaces = ()


# ==========================
# 📊 LIST MODELS
# ==========================

@router.get("/", response_model=List[ModelInfo])
async def list_models():
    """
    List all available models with their information
    """
    service = get_prediction_service()
    active_model = service.get_active_model_info()["name"]

    models = ModelRegistry.list_models()
    result = []

    for model in models:
        accuracy = _performance_data.get(model['name'], {}).get('best_accuracy', 0)

        result.append(ModelInfo(
            name=model['name'],
            description=model['description'],
            checkpoint_path=model.get('checkpoint'),
            checkpoint_exists=model.get('checkpoint_exists', False),
            accuracy=accuracy,
            is_active=(model['name'] == active_model)
        ))

    return result


# ==========================
# 🎯 ACTIVE MODEL
# ==========================

@router.get("/active")
async def get_active_model():
    """
    Get the currently active model
    """
    service = get_prediction_service()
    active = service.get_active_model_info()

    return {
        "active_model": active["name"],
        "accuracy": active["accuracy"]
    }


# ==========================
# 🔄 SWITCH MODEL (MAIN FEATURE)
# ==========================

@router.post("/switch", response_model=SwitchModelResponse)
async def switch_model(request: SwitchModelRequest):
    """
    Switch the active model for predictions (REAL SWITCH)
    """
    try:
        service = get_prediction_service()
        result = service.switch_model(request.model_name)

        return SwitchModelResponse(
            message=result["message"],
            active_model=result["active_model"],
            accuracy=result["accuracy"]
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ==========================
# 📈 COMPARE MODELS
# ==========================

@router.get("/compare")
async def compare_models():
    """
    Get comparison of all models
    """
    return {
        "models": _performance_data,
        "best_model": max(
            _performance_data.items(),
            key=lambda x: x[1].get('best_accuracy', 0)
        )[0] if _performance_data else None
    }


# ==========================
# 🔍 MODEL DETAILS
# ==========================

@router.get("/{model_name}")
async def get_model_details(model_name: str):
    """
    Get detailed information about a specific model
    """
    service = get_prediction_service()
    active_model = service.get_active_model_info()["name"]

    model_info = ModelRegistry.get_model_info(model_name)
    if not model_info:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")

    accuracy = _performance_data.get(model_name, {}).get('best_accuracy', 0)
    checkpoint_path = ModelRegistry.get_checkpoint_path(model_name)

    return {
        "name": model_name,
        "description": model_info['description'],
        "accuracy": accuracy,
        "checkpoint_path": checkpoint_path,
        "checkpoint_exists": os.path.exists(checkpoint_path) if checkpoint_path else False,
        "is_active": model_name == active_model
    }


# ==========================
# 📊 PERFORMANCE SUMMARY
# ==========================

@router.get("/performance/summary")
async def get_performance_summary():
    """
    Get performance summary for all models (for dashboard)
    """
    if not _performance_data:
        raise HTTPException(status_code=404, detail="Performance data not found")

    best_model = max(
        _performance_data.items(),
        key=lambda x: x[1].get('best_accuracy', 0)
    )[0]

    summary = []

    for model_name, data in _performance_data.items():
        summary.append({
            "model": model_name,
            "accuracy": data.get('best_accuracy', 0),
            "precision": data.get('precision'),
            "recall": data.get('recall'),
            "f1": data.get('f1'),
            "is_best": model_name == best_model
        })

    return {
        "models": summary,
        "best_model": best_model
    }