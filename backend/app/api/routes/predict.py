"""
Prediction API endpoints
"""
from backend.app.core import pydantic_fix
from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import time
import io
from PIL import Image

from backend.app.services.prediction_service import PredictionService
from backend.app.models.schemas import PredictionResponse
from backend.app.database.connection import db_manager
from backend.app.services.prediction_service import get_prediction_service
# Initialize router
router = APIRouter()

class PredictionRequest(BaseModel):
    """Request model for base64 image"""
    image: str
    generate_heatmap: bool = True

@router.post("/upload", response_model=PredictionResponse)
async def predict_upload(
    file: UploadFile = File(...),
    generate_heatmap: bool = Form(True)
):
    """
    Predict from uploaded image file
    """
    start_time = time.time()
    
    try:
        # Read and validate image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Get prediction service
        service = get_prediction_service()
        
        # Get prediction with explanation
        result = service.predict_with_explanation(image)
        
        # Calculate total time
        total_time = (time.time() - start_time) * 1000
        
        # Prepare response
        response = {
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "class_probabilities": result["class_probabilities"],
            "heatmap_path": f"/{result['heatmap_path']}" if result.get("heatmap_path") else None,
            "overlay_path": f"/{result['overlay_path']}" if result.get("overlay_path") else None,
            "image_path": result.get("image_path"),
            "processing_time_ms": total_time,
            "model_version": result.get("model_version"),
            "model_accuracy": result.get("model_accuracy"),
            "filename": file.filename
        }
        db_id = db_manager.insert_prediction({
            "filename": file.filename,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "image_path": result.get("image_path"),
            "heatmap_path": result.get("heatmap_path"),
            "overlay_path": result.get("overlay_path"),
            "class_probabilities": result["class_probabilities"],
            "processing_time_ms": total_time,
            "model_version": result.get("model_version"),
            "model_accuracy": result.get("model_accuracy")
        })

        print("🔥 Saved to DB with ID:", db_id)      
        return JSONResponse(content=response)
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/base64", response_model=PredictionResponse)
async def predict_base64(request: PredictionRequest):
    """
    Predict from base64 encoded image
    """
    start_time = time.time()
    
    try:
        # Get prediction service
        service = get_prediction_service()
        
        # Predict from base64
        result = service.predict_with_explanation(request.image)
        
        # Calculate total time
        total_time = (time.time() - start_time) * 1000
        
        # Prepare response
        response = {
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "class_probabilities": result["class_probabilities"],
            "heatmap_path": f"/{result['heatmap_path']}" if result.get("heatmap_path") else None,
            "overlay_path": f"/{result['overlay_path']}" if result.get("overlay_path") else None,
            "image_path": result.get("image_path"),
            "processing_time_ms": total_time,
            "model_version": result.get("model_version"),
            "model_accuracy": result.get("model_accuracy"),
        }
        
        return JSONResponse(content=response)
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/url")
async def predict_url(image_url: str):
    """
    Predict from image URL (downloads image first)
    """
    import requests
    
    try:
        # Download image
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        
        # Open image
        image = Image.open(io.BytesIO(response.content)).convert('RGB')
        
        # Get prediction service
        service = get_prediction_service()
        
        # Predict
        result = service.predict_with_explanation(image)
        
        return JSONResponse(content={
            **result,
            "model_version": result.get("model_version"),
            "model_accuracy": result.get("model_accuracy"),
        }) 
    except requests.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Failed to download image: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/info")
async def model_info():
    """Get model information"""
    service = get_prediction_service()
    
    return {
        "model_type": "ResNet50",
        "task": "AI-generated image detection",
        "classes": ["REAL", "FAKE"],
        "input_size": "224x224",
        "performance": {
            "cifake_accuracy": "97.22%",
            "generalization_accuracy": "91.70%"
        },
        "explainability": "GradCAM heatmaps"
    }

@router.post("/batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Predict multiple images in batch
    """
    try:
        images = []
        for file in files:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            images.append(image)
        
        service = get_prediction_service()
        results = service.predict_batch(images, generate_explanations=True)
        
        return JSONResponse(content={
            "count": len(results),
            "results": results
        })
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))