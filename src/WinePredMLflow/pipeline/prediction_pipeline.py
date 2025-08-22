import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class PredictionPipeline:
    def __init__(self):
        model_path = Path('artifacts/model_trainer/model.joblib')

        if not model_path.exists():
            logger.warning(f"Model file not found at {model_path}. Attempting to train model...")
            # Train the model by calling your training script
            exit_code = os.system("python main.py")
            if exit_code != 0:
                raise FileNotFoundError(f"Training failed. Model still not found at {model_path}")
            logger.info("Training complete. Loading model...")

        self.model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")

    def predict(self, data):
        prediction = self.model.predict(data)
        logger.info(f"Prediction generated: {prediction}")
        return prediction
