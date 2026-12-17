"""
FastAPI Main Application
"""
from backend.app.core import pydantic_fix
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
# 🔥 FORCE REGISTER ALL MODELS (CRITICAL)
from ai_model.models import resnet50
from ai_model.models import efficientnet
from ai_model.models import baseline_cnn

# 🔥 REGISTER CHECKPOINT PATHS (IMPORTANT)
from ai_model.training.model_registry import ModelRegistry

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
print("RESNET PATH:",
      os.path.join(BASE_DIR, "ai_model", "checkpoints", "resnet50", "best_model.pth"))
ModelRegistry.register_checkpoint(
    "baseline_cnn",
    os.path.join(BASE_DIR, "ai_model", "checkpoints", "baseline_cnn", "best_model.pth")
)

ModelRegistry.register_checkpoint(
    "resnet50",
    os.path.join(BASE_DIR, "ai_model", "checkpoints", "resnet50", "best_model.pth")
)

ModelRegistry.register_checkpoint(
    "efficientnet",
    os.path.join(BASE_DIR, "ai_model", "checkpoints", "efficientnet", "best_model.pth")
)
# Create FastAPI app
app = FastAPI(
    title="CIFAKE Detection API",
    description="AI-Generated Image Detection with Explainability",
    version="1.0.0"
)
# Import routes
from backend.app.api.routes import predict, history, dashboard, models
from backend.app.api.routes import analytics   # ✅ add
from backend.app.api.routes import training
# Configure CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create storage directories if they don't exist
os.makedirs("storage/uploads", exist_ok=True)
os.makedirs("storage/heatmaps", exist_ok=True)

# Serve static files (for accessing uploaded images and heatmaps)
app.mount("/storage", StaticFiles(directory="storage"), name="storage")

# Include routers
app.include_router(predict.router, prefix="/api/predict", tags=["Prediction"])
app.include_router(history.router, prefix="/api/history", tags=["History"])
app.include_router(dashboard.router, prefix="/api/dashboard", tags=["Dashboard"])
app.include_router(models.router, prefix="/api/models", tags=["Models"])
app.include_router(analytics.router, prefix="/api/analytics", tags=["Analytics"])
app.include_router(training.router, prefix="/api/training")
@app.get("/")
async def root():
    return {
        "message": "Detection API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "predict": "/api/predict",
            "history": "/api/history",
            "dashboard": "/api/dashboard",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": predict.prediction_service is not None
    }