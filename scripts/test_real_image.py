import sys
import os

# Fix Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_model.inference.predictor import Predictor


predictor = Predictor("ai_model/checkpoints/best_model.pth")

result = predictor.predict_from_path("test_images/fake4.png")

print(result)
