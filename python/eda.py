import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("cleaned_sensor_data.csv")

# Convert timestamp into datetime format
df["timestamp"] = pd.to_datetime(df["timestamp"])

print("========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# Set graph style
sns.set_theme(style="whitegrid")

# 1. Air quality condition distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="condition", order=["Good", "Moderate", "Poor"])
plt.title("Air Quality Condition Distribution")
plt.xlabel("Air Quality Condition")
plt.ylabel("Number of Readings")
plt.tight_layout()
plt.show()

# 2. Gas reading distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="gas_value", bins=15, kde=True)
plt.title("Gas Reading Distribution")
plt.xlabel("Gas Reading (Simulated Raw Value)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 3. Temperature distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="temperature", bins=15, kde=True)
plt.title("Temperature Distribution")
plt.xlabel("Temperature (°C)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 4. Humidity distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="humidity", bins=15, kde=True)
plt.title("Humidity Distribution")
plt.xlabel("Humidity (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 5. Gas readings over time
plt.figure(figsize=(10, 5))
plt.plot(df["timestamp"], df["gas_value"], marker="o")
plt.title("Gas Readings Over Time")
plt.xlabel("Timestamp")
plt.ylabel("Gas Reading (Simulated Raw Value)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 6. Correlation between numerical features
numeric_df = df[
    ["gas_value", "particulate_value", "temperature", "humidity"]
]

plt.figure(figsize=(7, 5))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Sensor Feature Correlation")
plt.tight_layout()
plt.show()

print("\nEDA completed successfully!")
