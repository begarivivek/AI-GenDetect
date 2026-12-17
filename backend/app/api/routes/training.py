"""
Training history API endpoint
"""

from fastapi import APIRouter, HTTPException
import os
import json

router = APIRouter()

# Path to training history files
HISTORY_DIR = "ai_model/checkpoints"

@router.get("/history/{model_name}")
async def get_training_history(model_name: str):
    """
    Get training history for a specific model
    """
    history_file = os.path.join(HISTORY_DIR, f"{model_name}_training_history.json")
    
    if not os.path.exists(history_file):
        raise HTTPException(status_code=404, detail=f"Training history not found for {model_name}")
    
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    return history