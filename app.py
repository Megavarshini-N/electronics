import logging
from flask import Flask, render_template, request
import os
import numpy as np
import pandas as pd
from WinePredMLflow.pipeline.prediction_pipeline import PredictionPipeline

# ----------------- Logging Setup -----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),                # Console output
        logging.FileHandler("app.log", mode="a")  # Log file
    ]
)
logger = logging.getLogger(__name__)

# ----------------- Flask App -----------------
app = Flask(__name__)
logger.info("Flask app initialized.")

@app.route('/', methods=['GET'])
def homePage():
    logger.info("Home page requested.")
    return render_template("index.html")

@app.route('/train', methods=['GET'])
def training():
    logger.info("Training route called. Executing main.py...")
    exit_code = os.system("python main.py")
    if exit_code == 0:
        logger.info("Training completed successfully.")
        return "Training Successful!"
    else:
        logger.error(f"Training failed with exit code {exit_code}.")
        return "Training Failed!"

@app.route('/predict', methods=['POST', 'GET'])
def index():
    if request.method == 'POST':
        logger.info("Prediction request received (POST).")
        try:
            # Reading the inputs given by the user
            fixed_acidity = float(request.form['fixed_acidity'])
            logger.info(f"Fixed Acidity: {fixed_acidity}")

            volatile_acidity = float(request.form['volatile_acidity'])
            logger.info(f"Volatile Acidity: {volatile_acidity}")

            citric_acid = float(request.form['citric_acid'])
            logger.info(f"Citric Acid: {citric_acid}")

            residual_sugar = float(request.form['residual_sugar'])
            logger.info(f"Residual Sugar: {residual_sugar}")

            chlorides = float(request.form['chlorides'])
            logger.info(f"Chlorides: {chlorides}")

            free_sulfur_dioxide = float(request.form['free_sulfur_dioxide'])
            logger.info(f"Free Sulfur Dioxide: {free_sulfur_dioxide}")

            total_sulfur_dioxide = float(request.form['total_sulfur_dioxide'])
            logger.info(f"Total Sulfur Dioxide: {total_sulfur_dioxide}")

            density = float(request.form['density'])
            logger.info(f"Density: {density}")

            pH = float(request.form['pH'])
            logger.info(f"pH: {pH}")

            sulphates = float(request.form['sulphates'])
            logger.info(f"Sulphates: {sulphates}")

            alcohol = float(request.form['alcohol'])
            logger.info(f"Alcohol: {alcohol}")

            # Prepare data for prediction
            data = [fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides,
                    free_sulfur_dioxide, total_sulfur_dioxide, density, pH, sulphates, alcohol]
            data = np.array(data).reshape(1, 11)
            logger.info(f"Data reshaped for prediction: {data}")

            # Prediction
            obj = PredictionPipeline()
            logger.info("PredictionPipeline object created.")
            predict = obj.predict(data)
            logger.info(f"Prediction result: {predict}")

            return render_template('results.html', prediction=str(predict))

        except Exception as e:
            logger.exception(f"Error during prediction: {e}")
            return 'Something went wrong. Check logs for details.'

    else:
        logger.info("Prediction page requested (GET).")
        return render_template('index.html')

if __name__ == "__main__":
    logger.info("Starting Flask app on host 0.0.0.0, port 8080.")
    # app.run(host="0.0.0.0", port=8080, debug=True)
    app.run(host="0.0.0.0", port=8080)
