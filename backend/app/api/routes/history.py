"""
History API endpoints with database integration
"""
from backend.app.core import pydantic_fix
from fastapi import APIRouter, HTTPException, Query
from typing import List
from datetime import datetime
from pydantic import BaseModel

from backend.app.database.connection import db_manager
from backend.app.models.schemas import PredictionHistory

router = APIRouter()


# -------- Bulk Delete Schema --------
class BulkDeleteRequest(BaseModel):
    ids: List[int]


# -------- GET HISTORY --------
@router.get("/", response_model=List[PredictionHistory])
async def get_history(
    limit: int = Query(10, description="Number of records to return"),
):
    predictions = db_manager.get_recent_predictions(limit)

    result = []
    for pred in predictions:
        result.append(PredictionHistory(
            id=pred['id'],
            filename=pred['filename'],
            prediction=pred['prediction'],
            confidence=pred['confidence'],
            timestamp=datetime.fromisoformat(pred['timestamp']),
            image_path=pred['image_path'],
            heatmap_path=pred['heatmap_path'],
            model_version=pred.get('model_version'),
            processing_time_ms=pred.get('processing_time_ms')
        ))

    return result


# -------- STATS --------
@router.get("/stats")
async def get_history_stats():
    return db_manager.get_stats()


# -------- GET SINGLE --------
@router.get("/{prediction_id}", response_model=PredictionHistory)
async def get_prediction(prediction_id: int):
    prediction = db_manager.get_prediction_by_id(prediction_id)

    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found")

    return PredictionHistory(
        id=prediction['id'],
        filename=prediction['filename'],
        prediction=prediction['prediction'],
        confidence=prediction['confidence'],
        timestamp=datetime.fromisoformat(prediction['timestamp']),
        image_path=prediction['image_path'],
        heatmap_path=prediction['heatmap_path'],
        model_version=prediction.get('model_version'),
        processing_time_ms=prediction.get('processing_time_ms')
    )


# -------- DELETE SINGLE --------
@router.delete("/{prediction_id}")
async def delete_prediction(prediction_id: int):

    prediction = db_manager.get_prediction_by_id(prediction_id)

    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found")

    # Delete files first
    db_manager.delete_prediction_files(prediction_id)

    # Delete DB record
    success = db_manager.delete_prediction(prediction_id)

    if success:
        return {"message": "Prediction deleted successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to delete prediction")


# -------- BULK DELETE --------
@router.post("/bulk-delete")
async def bulk_delete_predictions(request: BulkDeleteRequest):

    if not request.ids:
        raise HTTPException(status_code=400, detail="No IDs provided")

    deleted_count = 0
    failed_ids = []

    for pred_id in request.ids:
        prediction = db_manager.get_prediction_by_id(pred_id)

        if prediction:
            db_manager.delete_prediction_files(pred_id)
            success = db_manager.delete_prediction(pred_id)

            if success:
                deleted_count += 1
            else:
                failed_ids.append(pred_id)
        else:
            failed_ids.append(pred_id)

    return {
        "message": f"Deleted {deleted_count} predictions",
        "deleted_count": deleted_count,
        "failed_ids": failed_ids
    }

# -------- CLEANUP OLD --------
@router.delete("/cleanup/{days}")
async def cleanup_old_predictions(days: int = 30):

    old_predictions = db_manager.get_predictions_older_than(days)

    for pred in old_predictions:
        db_manager.delete_prediction_files(pred['id'])

    deleted = db_manager.delete_old_records(days)

    return {
        "message": f"Deleted {deleted} records older than {days} days",
        "deleted_count": deleted
    }