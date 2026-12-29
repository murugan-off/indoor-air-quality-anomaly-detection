import time
import csv
import os
import math

from flask import Flask, render_template_string, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# LOAD MACHINE LEARNING MODEL
model = joblib.load("indoor_air_quality_model.pkl")

# CSV FILE FOR RAW SENSOR DATA
CSV_FILE = "raw_sensor_data.csv"

CSV_FIELDS = [
    "timestamp",
    "device_id",
    "gas_value",
    "particulate_value",
    "temperature",
    "humidity",
    "sensor_status",
    "condition"
]

# LATEST SENSOR READING
latest_data = {
    "timestamp": None,
    "device_id": None,
    "gas_value": None,
    "particulate_value": None,
    "temperature": None,
    "humidity": None,
    "sensor_status": "Waiting",
    "prediction": "Waiting",
    "ml_prediction": "Waiting"
}

# RECENT SENSOR HISTORY
history = []


# RECEIVE SENSOR DATA
@app.route("/sensor", methods=["POST"])
def receive_sensor():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON data"}), 400

    if not all(field in data for field in CSV_FIELDS):
        return jsonify({"error": "Missing sensor fields"}), 400

    try:
        gas_value = int(data["gas_value"])
        particulate_value = float(data["particulate_value"])
        temperature = float(data["temperature"])
        humidity = float(data["humidity"])

        numeric_values = [
            gas_value,
            particulate_value,
            temperature,
            humidity
        ]

        if not all(math.isfinite(value) for value in numeric_values):
            return jsonify({"error": "Non-finite sensor value"}), 400

        if gas_value < 0:
            return jsonify({"error": "Invalid gas reading"}), 400

        if not 0 <= particulate_value <= 1000:
            return jsonify({"error": "Invalid particulate reading"}), 400

        if not -50 <= temperature <= 100:
            return jsonify({"error": "Invalid temperature"}), 400

        if not 0 <= humidity <= 100:
            return jsonify({"error": "Invalid humidity"}), 400

    except (ValueError, TypeError, OverflowError):
        return jsonify({"error": "Invalid numeric values"}), 400

    condition = data["condition"]

    if condition not in ["Good", "Moderate", "Poor"]:
        return jsonify({"error": "Invalid condition"}), 400

    timestamp = data["timestamp"]
    device_id = data["device_id"]
    sensor_status = data["sensor_status"]

    if not all(
        isinstance(value, str) and value.strip()
        for value in [timestamp, device_id, sensor_status]
    ):
        return jsonify({"error": "Invalid text fields"}), 400

    # CREATE SENSOR RECORD
    record = {
        "timestamp": timestamp,
        "device_id": device_id,
        "gas_value": gas_value,
        "particulate_value": particulate_value,
        "temperature": temperature,
        "humidity": humidity,
        "sensor_status": sensor_status,
        "condition": condition
    }

    # SAVE RAW DATA TO CSV
    file_exists = os.path.exists(CSV_FILE)

    with open(CSV_FILE, "a", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        if not file_exists or os.path.getsize(CSV_FILE) == 0:
            writer.writeheader()

        writer.writerow(record)

    # MACHINE LEARNING PREDICTION
    ml_prediction = model.predict(
        pd.DataFrame({"gas_value": [gas_value]})
    )[0]

    # UPDATE LATEST DATA
    latest_data.update({
        "timestamp": timestamp,
        "device_id": device_id,
        "gas_value": gas_value,
        "particulate_value": particulate_value,
        "temperature": temperature,
        "humidity": humidity,
        "sensor_status": sensor_status,
        "prediction": condition,
        "ml_prediction": str(ml_prediction)
    })

    # ADD READING TO HISTORY
    history.append({
        "time": time.strftime("%H:%M:%S"),
        **record
    })

    # KEEP ONLY LATEST 30 READINGS
    if len(history) > 30:
        history.pop(0)

    return jsonify(latest_data)


# LATEST SENSOR DATA
@app.route("/latest")
def get_latest():

    response = jsonify(latest_data)
    response.headers["Cache-Control"] = "no-store"

    return response


# SENSOR HISTORY
@app.route("/history")
def get_history():

    response = jsonify(history)
    response.headers["Cache-Control"] = "no-store"

    return response


# DASHBOARD
@app.route("/")
def dashboard():

    return render_template_string("""
<!DOCTYPE html>
<html>

<head>

    <title>Indoor Air Quality Monitoring</title>

    <meta name="viewport" content="width=device-width, initial-scale=1">

    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <style>

        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            padding: 25px;
            font-family: Arial, sans-serif;
            background: #0b1120;
            color: #e5e7eb;
            transition: background 0.4s;
        }

        .container {
            max-width: 1250px;
            margin: auto;
        }

        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 15px;
            margin-bottom: 30px;
        }

        .header h1 {
            margin: 0;
            font-size: 27px;
            color: white;
        }

        .header p {
            color: #94a3b8;
            margin-bottom: 0;
        }

        .connection {
            background: #123b2b;
            color: #4ade80;
            padding: 10px 16px;
            border-radius: 20px;
            font-size: 13px;
        }

        .connection.offline {
            background: #7f1d1d;
            color: #fecaca;
        }

        .cards {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-bottom: 22px;
        }

        .card {
            background: #151f32;
            padding: 24px;
            border: 1px solid #273449;
            border-radius: 15px;
        }

        .card-title {
            color: #94a3b8;
            font-size: 14px;
            margin-bottom: 15px;
        }

        .card-value {
            font-size: 30px;
            font-weight: bold;
            color: white;
        }

        .card-subtitle {
            color: #64748b;
            font-size: 12px;
            margin-top: 10px;
        }

        #status {
            font-size: 27px;
            font-weight: bold;
        }

        #indicator {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 8px;
        }

        .flashing {
            animation: flash 0.5s infinite alternate;
        }

        @keyframes flash {
            from { opacity: 1; }
            to { opacity: 0.15; }
        }

        /* ADDITIONAL SENSOR CARDS */

        .info-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-bottom: 22px;
        }

        .info-card {
            background: #151f32;
            padding: 22px;
            border: 1px solid #273449;
            border-radius: 15px;
        }

        .info-label {
            color: #94a3b8;
            font-size: 13px;
            margin-bottom: 12px;
        }

        .info-value {
            font-size: 26px;
            font-weight: bold;
            color: white;
            overflow-wrap: anywhere;
        }

        .info-subtitle {
            color: #64748b;
            font-size: 11px;
            margin-top: 8px;
        }

        /* DEVICE INFORMATION */

        .device-details {
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            background: #151f32;
            border: 1px solid #273449;
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 22px;
            color: #94a3b8;
            font-size: 13px;
        }

        .device-details strong {
            color: white;
        }

        .main-grid {
            display: grid;
            grid-template-columns: 1fr 1.5fr;
            gap: 20px;
            margin-bottom: 22px;
        }

        .gauge-card {
            text-align: center;
        }

        .gauge {
            width: 210px;
            height: 210px;
            border-radius: 50%;
            margin: 25px auto;
            background: conic-gradient(
                #22c55e 0deg 120deg,
                #facc15 120deg 240deg,
                #ef4444 240deg 360deg
            );
            position: relative;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .gauge::before {
            content: "";
            position: absolute;
            width: 170px;
            height: 170px;
            border-radius: 50%;
            background: #151f32;
        }

        .gauge-content {
            position: absolute;
            text-align: center;
        }

        .gauge-number {
            font-size: 34px;
            font-weight: bold;
            color: white;
        }

        .gauge-label {
            font-size: 12px;
            color: #94a3b8;
            margin-top: 5px;
        }

        .gauge-needle {
            position: absolute;
            width: 4px;
            height: 83px;
            background: white;
            bottom: 50%;
            left: calc(50% - 2px);
            transform-origin: bottom center;
            transform: rotate(-90deg);
            border-radius: 5px;
            z-index: 2;
            transition: transform 0.5s;
        }

        .gauge-center {
            position: absolute;
            width: 13px;
            height: 13px;
            background: white;
            border-radius: 50%;
            z-index: 3;
        }

        .gauge-scale {
            color: #94a3b8;
            font-size: 12px;
        }

        .graph-card {
            min-height: 350px;
        }

        .graph-area {
            position: relative;
            height: 280px;
            width: 100%;
        }

        .statistics {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-bottom: 22px;
        }

        .stat-value {
            font-size: 25px;
            font-weight: bold;
            color: white;
        }

        body.poor {
            background: #190d14;
        }

        body.poor .card,
        body.poor .info-card {
            border-color: #7f1d1d;
        }

        .alert-message {
            display: none;
            background: #7f1d1d;
            color: white;
            padding: 12px;
            border-radius: 10px;
            margin-bottom: 20px;
            text-align: center;
            font-weight: bold;
        }

        body.poor .alert-message {
            display: block;
        }

        .footer {
            text-align: center;
            color: #64748b;
            font-size: 12px;
            margin-top: 30px;
        }

        @media (max-width: 900px) {

            .info-grid {
                grid-template-columns: repeat(2, 1fr);
            }

            .main-grid {
                grid-template-columns: 1fr;
            }

        }

        @media (max-width: 750px) {

            .cards,
            .statistics {
                grid-template-columns: 1fr;
            }

            body {
                padding: 15px;
            }

            .header h1 {
                font-size: 21px;
            }

        }

        @media (max-width: 450px) {

            .info-grid {
                grid-template-columns: 1fr;
            }

        }

    </style>

</head>

<body>

<div class="container">

    <div class="header">

        <div>
            <h1>Indoor Air Quality Monitoring</h1>
            <p>Smart Environmental Monitoring Dashboard</p>
        </div>

        <div class="connection" id="connection">
            ● CONNECTING...
        </div>

    </div>

    <div class="alert-message" id="alertMessage">
        WARNING: POOR AIR QUALITY DETECTED
    </div>

    <!-- MAIN SENSOR CARDS -->

    <div class="cards">

        <div class="card">
            <div class="card-title">GAS SENSOR READING</div>
            <div class="card-value" id="gas">--</div>
            <div class="card-subtitle">Simulated sensor value</div>
        </div>

        <div class="card">
            <div class="card-title">AIR QUALITY STATUS</div>
            <div id="status">Waiting</div>
            <div class="card-subtitle">Current simulated condition</div>
        </div>

        <div class="card">
            <div class="card-title">ML MODEL PREDICTION</div>
            <div class="card-value" id="mlPrediction">--</div>
            <div class="card-subtitle">Independent model output</div>
        </div>

    </div>

    <!-- ADDITIONAL SENSOR CARDS -->

    <div class="info-grid">

        <div class="info-card">
            <div class="info-label">PARTICULATE READING</div>
            <div class="info-value" id="particulate">--</div>
            <div class="info-subtitle">Simulated value (not PM2.5)</div>
        </div>

        <div class="info-card">
            <div class="info-label">TEMPERATURE</div>
            <div class="info-value" id="temperature">--</div>
            <div class="info-subtitle">Simulated temperature</div>
        </div>

        <div class="info-card">
            <div class="info-label">HUMIDITY</div>
            <div class="info-value" id="humidity">--</div>
            <div class="info-subtitle">Simulated humidity</div>
        </div>

        <div class="info-card">
            <div class="info-label">DEVICE STATUS</div>
            <div class="info-value" id="deviceStatus">Waiting</div>
            <div class="info-subtitle">Sensor connection status</div>
        </div>

    </div>

    <!-- DEVICE DETAILS -->

    <div class="device-details">

        <div>
            DEVICE ID:
            <strong id="deviceId">--</strong>
        </div>

        <div>
            LAST UPDATED:
            <strong id="lastUpdated">--</strong>
        </div>

    </div>

    <!-- GAUGE AND LIVE GRAPH -->

    <div class="main-grid">

        <div class="card gauge-card">

            <div class="card-title">AIR QUALITY GAUGE</div>

            <div class="gauge">

                <div class="gauge-needle" id="needle"></div>
                <div class="gauge-center"></div>

                <div class="gauge-content">
                    <div class="gauge-number" id="gaugeValue">--</div>
                    <div class="gauge-label">GAS READING</div>
                </div>

            </div>

            <div class="gauge-scale">0 - 2000</div>

            <div class="card-subtitle">
                Green: Good | Yellow: Moderate | Red: Poor
            </div>

        </div>

        <div class="card graph-card">

            <div class="card-title">LIVE GAS READING HISTORY</div>

            <div class="graph-area">
                <canvas id="airGraph"></canvas>
            </div>

        </div>

    </div>

    <!-- STATISTICS -->

    <div class="statistics">

        <div class="card">
            <div class="card-title">AVERAGE READING</div>
            <div class="stat-value" id="average">--</div>
        </div>

        <div class="card">
            <div class="card-title">HIGHEST READING</div>
            <div class="stat-value" id="highest">--</div>
        </div>

        <div class="card">
            <div class="card-title">LOWEST READING</div>
            <div class="stat-value" id="lowest">--</div>
        </div>

    </div>

    <div class="footer">
        Indoor Air Quality Monitoring System |
        Machine Learning and IoT Demonstration |
        Simulated Sensor Data
    </div>

</div>


<script>

// AUDIO SYSTEM

let audioContext = null;
let oscillator = null;
let gainNode = null;
let soundEnabled = false;
let poorActive = false;

document.addEventListener("click", async function enableAudio() {

    if (!audioContext) {

        audioContext = new (
            window.AudioContext ||
            window.webkitAudioContext
        )();

    }

    if (audioContext.state === "suspended") {
        await audioContext.resume();
    }

    soundEnabled = true;

    document.removeEventListener("click", enableAudio);

    if (poorActive) {
        startBuzzer();
    }

});

function startBuzzer() {

    if (!soundEnabled || oscillator) return;

    oscillator = audioContext.createOscillator();
    gainNode = audioContext.createGain();

    oscillator.type = "sawtooth";
    oscillator.frequency.value = 800;

    gainNode.gain.value = 0.12;

    oscillator.connect(gainNode);
    gainNode.connect(audioContext.destination);

    oscillator.start();

}

function stopBuzzer() {

    if (oscillator) {

        oscillator.stop();
        oscillator.disconnect();
        gainNode.disconnect();

        oscillator = null;
        gainNode = null;

    }

}


// GRAPH

const ctx = document
    .getElementById("airGraph")
    .getContext("2d");

function getConditionColor(condition) {

    if (condition === "Good") return "#22c55e";
    if (condition === "Moderate") return "#facc15";
    if (condition === "Poor") return "#ef4444";

    return "#38bdf8";

}

const airGraph = new Chart(ctx, {

    type: "line",

    data: {

        labels: [],

        datasets: [{

            label: "Gas Reading",
            data: [],
            borderColor: "#38bdf8",
            borderWidth: 3,
            pointRadius: 4,
            pointHoverRadius: 7,
            tension: 0.3,
            fill: false,

            segment: {

                borderColor: function(context) {

                    const point = context.p1?.raw;

                    return getConditionColor(
                        point?.condition
                    );

                }

            },

            pointBackgroundColor: function(context) {

                const point = context.raw;

                return getConditionColor(
                    point?.condition
                );

            }

        }]

    },

    options: {

        responsive: true,
        maintainAspectRatio: false,
        animation: false,

        scales: {

            y: {

                min: 0,
                max: 2000,

                ticks: {
                    color: "#94a3b8",
                    stepSize: 500
                },

                grid: {
                    color: "#293449"
                },

                title: {
                    display: true,
                    text: "Gas Reading",
                    color: "#94a3b8"
                }

            },

            x: {

                ticks: {
                    color: "#94a3b8",
                    maxTicksLimit: 8
                },

                grid: {
                    color: "#293449"
                },

                title: {
                    display: true,
                    text: "Time",
                    color: "#94a3b8"
                }

            }

        },

        plugins: {

            legend: {

                labels: {
                    color: "#e5e7eb"
                }

            }

        }

    }

});


// CONNECTION STATUS

function setConnectionStatus(online) {

    const connection =
        document.getElementById("connection");

    if (online) {

        connection.innerText = "● LIVE CONNECTION";
        connection.classList.remove("offline");

    } else {

        connection.innerText = "● SERVER DISCONNECTED";
        connection.classList.add("offline");

    }

}


// UPDATE DASHBOARD

async function updateDashboard() {

    try {

        const response = await fetch(
            "/latest?t=" + Date.now(),
            { cache: "no-store" }
        );

        if (!response.ok) {
            throw new Error("Server response error");
        }

        const data = await response.json();

        setConnectionStatus(true);

        // MAIN SENSOR VALUES

        document.getElementById("gas").innerText =
            data.gas_value ?? "--";

        document.getElementById("gaugeValue").innerText =
            data.gas_value ?? "--";

        document.getElementById("mlPrediction").innerText =
            data.ml_prediction ?? "--";


        // ADDITIONAL SENSOR VALUES

        document.getElementById("particulate").innerText =
            data.particulate_value ?? "--";

        document.getElementById("temperature").innerText =
            data.temperature !== null && data.temperature !== undefined
                ? data.temperature + " °C"
                : "--";

        document.getElementById("humidity").innerText =
            data.humidity !== null && data.humidity !== undefined
                ? data.humidity + " %"
                : "--";


        // DEVICE STATUS

        const deviceStatus =
            document.getElementById("deviceStatus");

        deviceStatus.innerText =
            data.sensor_status ?? "Waiting";

        deviceStatus.style.color =
            data.sensor_status === "Online"
                ? "#22c55e"
                : "#ef4444";


        // DEVICE INFORMATION

        document.getElementById("deviceId").innerText =
            data.device_id ?? "--";

        document.getElementById("lastUpdated").innerText =
            data.timestamp
                ? new Date(data.timestamp).toLocaleString()
                : "--";


        // AIR QUALITY CONDITION

        const status =
            document.getElementById("status");

        status.innerHTML =
            '<span id="indicator"></span>' + data.prediction;
