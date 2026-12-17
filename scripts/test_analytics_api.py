"""
Test analytics API endpoints
"""

import requests
import json

BASE_URL = "http://localhost:8000/api/analytics"

def test_analytics():
    print("=" * 60)
    print("📊 TESTING ANALYTICS API")
    print("=" * 60)
    
    endpoints = [
        ("confusion-matrix", "Confusion Matrix"),
        ("roc-curve", "ROC Curve"),
        ("per-generator", "Per-Generator Accuracy"),
        ("confidence-distribution", "Confidence Distribution"),
        ("summary", "Analytics Summary"),
        ("insights", "Model Insights"),
        ("performance-over-time", "Performance Over Time")
    ]
    
    for endpoint, name in endpoints:
        print(f"\n📌 {name}:")
        try:
            response = requests.get(f"{BASE_URL}/{endpoint}", params={"days": 30})
            if response.status_code == 200:
                data = response.json()
                print(f"   ✅ Status: 200 OK")
                if endpoint == "confusion-matrix":
                    print(f"      Matrix: {data['matrix']}")
                    print(f"      Accuracy: {data['metrics']['accuracy']:.4f}")
                elif endpoint == "roc-curve":
                    print(f"      AUC: {data['auc']:.4f}")
                elif endpoint == "summary":
                    print(f"      Total: {data['summary']['total_predictions']}")
                    print(f"      Accuracy: {data['summary']['overall_accuracy']:.4f}")
                elif endpoint == "insights":
                    for insight in data['insights'][:3]:
                        print(f"      • {insight}")
            else:
                print(f"   ❌ Error: {response.status_code}")
        except Exception as e:
            print(f"   ❌ Connection error: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Analytics API test complete!")
    print("=" * 60)

if __name__ == "__main__":
    test_analytics()