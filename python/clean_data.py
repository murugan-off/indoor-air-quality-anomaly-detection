import pandas as pd

# 1. Load the original raw sensor data
input_file = "raw_sensor_data.csv"
output_file = "cleaned_sensor_data.csv"

df = pd.read_csv(input_file)

print("========== ORIGINAL DATA ==========")
print("Total records:", len(df))
print(df.head())

# 2. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 3. Remove duplicate records
before_duplicates = len(df)
df = df.drop_duplicates()
duplicates_removed = before_duplicates - len(df)

print("\nDuplicate records removed:", duplicates_removed)

# 4. Convert columns to correct data types
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

numeric_columns = [
    "gas_value",
    "particulate_value",
    "temperature",
    "humidity"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# 5. Remove records with missing or invalid values
before_invalid = len(df)

df = df.dropna(subset=[
    "timestamp",
    "device_id",
    "gas_value",
    "particulate_value",
    "temperature",
    "humidity",
    "sensor_status",
    "condition"
])

valid_conditions = ["Good", "Moderate", "Poor"]

df = df[
    (df["gas_value"].between(0, 4095)) &
    (df["particulate_value"].between(0, 1000)) &
    (df["temperature"].between(-50, 100)) &
    (df["humidity"].between(0, 100)) &
    (df["condition"].isin(valid_conditions)) &
    (df["device_id"].astype(str).str.strip() != "") &
    (df["sensor_status"].astype(str).str.strip() != "")
].copy()

invalid_removed = before_invalid - len(df)

# 6. Sort records by timestamp
df = df.sort_values(by="timestamp")

# 7. Save cleaned data separately
df.to_csv(output_file, index=False)

# 8. Display cleaning results
print("\n========== CLEANING SUMMARY ==========")
print("Duplicate records removed:", duplicates_removed)
print("Invalid records removed:", invalid_removed)
print("Final records:", len(df))
print("Cleaned data saved to:", output_file)

print("\n========== CLEANED DATA ==========")
print(df.head())

print("\nData cleaning completed successfully!")
