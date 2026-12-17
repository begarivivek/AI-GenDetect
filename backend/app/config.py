"""
Configuration loader from environment variables
"""

import os
from dotenv import load_dotenv
from pathlib import Path

# Load .env file
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(dotenv_path=env_path)

class Config:
    """Application configuration"""
    
    # App
    APP_NAME = os.getenv('APP_NAME', 'CIFAKE Detection API')
    VERSION = os.getenv('VERSION', '1.0.0')
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'
    
    # Database
    DATABASE_PATH = os.getenv('DATABASE_PATH', 'database/cifake.db')
    
    # Model
    MODEL_PATH = os.getenv('MODEL_PATH', 'ai_model/checkpoints/best_model.pth')
    MODEL_VERSION = os.getenv('MODEL_VERSION', 'resnet50_v1')
    
    # Storage
    UPLOAD_DIR = os.getenv('UPLOAD_DIR', 'storage/uploads')
    HEATMAP_DIR = os.getenv('HEATMAP_DIR', 'storage/heatmaps')
    MAX_UPLOAD_SIZE = int(os.getenv('MAX_UPLOAD_SIZE', 10485760))
    
    # CORS
    ALLOWED_ORIGINS = os.getenv('ALLOWED_ORIGINS', 'http://localhost:3000').split(',')
    
    # Security
    API_KEY_ENABLED = os.getenv('API_KEY_ENABLED', 'False').lower() == 'true'
    
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print("\n" + "="*60)
        print("📋 CONFIGURATION")
        print("="*60)
        print(f"App Name: {cls.APP_NAME}")
        print(f"Version: {cls.VERSION}")
        print(f"Debug: {cls.DEBUG}")
        print(f"\nDatabase: {cls.DATABASE_PATH}")
        print(f"Model: {cls.MODEL_PATH}")
        print(f"\nUpload Dir: {cls.UPLOAD_DIR}")
        print(f"Heatmap Dir: {cls.HEATMAP_DIR}")
        print(f"Max Upload: {cls.MAX_UPLOAD_SIZE/1024/1024:.1f}MB")
        print(f"\nAllowed Origins: {cls.ALLOWED_ORIGINS}")
        print("="*60)