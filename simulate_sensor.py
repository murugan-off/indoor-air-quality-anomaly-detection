import requests
import random
import time
from datetime import datetime

URL = "http://127.0.0.1:5000/sensor"

DEVICE_ID = "ESP32_001"

while True:

    # Generate air quality condition
    condition = random.choice(["Good", "Moderate", "Poor"])

    # Generate simulated gas readings
    if condition == "Good":
        gas_value = random.randint(300, 700)

    elif condition == "Moderate":
        gas_value = random.randint(701, 1400)

    else:
        gas_value = random.randint(1401, 2000)

    # Generate additional simulated sensor readings
    particulate_value = random.randint(5, 150)
    temperature = round(random.uniform(24, 35), 1)
    humidity = round(random.uniform(35, 75), 1)

    # Create complete sensor data
    data = {
        "timestamp": datetime.now().isoformat(),
        "device_id": DEVICE_ID,
        "gas_value": gas_value,
        "particulate_value": particulate_value,
        "temperature": temperature,
        "humidity": humidity,
        "sensor_status": "Online",
        "condition": condition
    }

    try:
        response = requests.post(
            URL,
            json=data,
            timeout=5
        )

        response.raise_for_status()

        print("Sent successfully!")
        print("Timestamp:", data["timestamp"])
        print("Device ID:", DEVICE_ID)
        print("Gas Reading:", gas_value)
        print("Particulate Reading:", particulate_value)
        print("Temperature:", temperature)
        print("Humidity:", humidity)
        print("Sensor Status:", data["sensor_status"])
        print("Air Quality:", condition)
        print("Server Response:", response.json())
        print("--------------------------")

    except requests.exceptions.RequestException as error:
        print("Connection Error:", error)

    time.sleep(3)
