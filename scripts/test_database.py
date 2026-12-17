"""
Test database functionality
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.app.database.connection import db_manager
from datetime import datetime
import random

def test_database():
    """Test database operations"""
    
    print("="*60)
    print("TESTING DATABASE")
    print("="*60)
    
    # Insert test predictions
    print("\n📝 Inserting test predictions...")
    for i in range(5):
        pred_data = {
            'filename': f'test_image_{i}.jpg',
            'prediction': random.choice(['REAL', 'FAKE']),
            'confidence': random.uniform(0.7, 0.99),
            'image_path': f'storage/uploads/test_{i}.jpg',
            'heatmap_path': f'storage/heatmaps/test_{i}_heatmap.jpg',
            'class_probabilities': {'REAL': 0.3, 'FAKE': 0.7},
            'processing_time_ms': random.uniform(40, 60),
            'model_version': 'resnet50_v1'
        }
        
        pred_id = db_manager.insert_prediction(pred_data)
        print(f"   Inserted prediction {i+1} with ID: {pred_id}")
    
    # Get recent predictions
    print("\n📊 Recent predictions:")
    recent = db_manager.get_recent_predictions(5)
    for pred in recent:
        print(f"   ID: {pred['id']}, {pred['prediction']} "
              f"({pred['confidence']:.2f}) - {pred['filename']}")
    
    # Get stats
    print("\n📈 Database stats:")
    stats = db_manager.get_stats(7)
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    print("\n✅ Database test completed!")

if __name__ == "__main__":
    test_database()