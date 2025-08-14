import torch
import pandas as pd

class StockPredictor:
    def __init__(self, model_path):
        self.model = torch.load(model_path)
        self.model.eval()
    
    def predict(self, data):
        # Preprocess data
        # Return "UP" or "DOWN"
        return "UP"

predictor = StockPredictor('ml_model/model.pth')
