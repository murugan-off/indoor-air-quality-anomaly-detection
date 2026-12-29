# Indoor Air Quality Anomaly Detection & Predictive Alert Dashboard

A student project demonstrating indoor air-quality monitoring using simulated sensor readings, a Flask web dashboard, and a machine-learning model.

## Project features

- Receives sensor data through a Flask HTTP endpoint.
- Displays gas sensor readings and simulated particulate, temperature, and humidity values.
- Shows the supplied air-quality condition and an independent machine-learning prediction.
- Displays a live reading history, gauge, and basic statistics.
- Saves incoming readings to a CSV file.
- Provides a browser alert sound when the dashboard reports poor air quality (after the user interacts with the page).

## Project files

- `app.py` — Flask server and web dashboard.
- `simulate_sensor.py` — sends simulated readings to the Flask server.
- `indoor_air_quality_model.pkl` — trained machine-learning model required by `app.py`.
- `python/` — scripts for data cleaning, exploratory analysis, model training, and inspection.

## Setup

1. Install Python 3.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment if desired.
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Place `indoor_air_quality_model.pkl` in the same folder as `app.py`.
6. Start the Flask dashboard:

   ```bash
   python app.py
   ```

7. In another terminal, run the simulator:

   ```bash
   python simulate_sensor.py
   ```

8. Open http://127.0.0.1:5000 in a browser.

## Important note

This project uses simulated sensor values for demonstration. The displayed gas and particulate readings are not calibrated PPM or certified PM2.5 measurements, and the dashboard is not a certified air-quality or safety device. Model results depend on the training data and should not be treated as proof of real-world accuracy.

## Technologies

Python, Flask, pandas, scikit-learn, joblib, HTML, CSS, JavaScript, and Chart.js.
