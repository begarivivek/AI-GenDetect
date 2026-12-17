"""
Script to run the FastAPI server
"""

import uvicorn
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Starting CIFAKE Detection API Server")
    print("=" * 60)
    print("\n📊 API will be available at:")
    print("   ➜ Local: http://127.0.0.1:8000")
    print("   ➜ Docs:  http://127.0.0.1:8000/docs")
    print("   ➜ Redoc: http://127.0.0.1:8000/redoc")
    print("\n📁 Storage directories:")
    print("   ➜ Uploads:  storage/uploads/")
    print("   ➜ Heatmaps: storage/heatmaps/")
    print("\n" + "=" * 60)
    
    uvicorn.run(
        "backend.app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info"
    )