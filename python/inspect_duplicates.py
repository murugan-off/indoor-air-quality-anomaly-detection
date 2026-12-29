import pandas as pd

df = pd.read_csv("combined_air_quality_data.csv")

print("========== UNIQUE DATA COMBINATIONS ==========")

unique_data = df.drop_duplicates(
    subset=["ppm_setting", "gas_value"]
)

print(unique_data.sort_values("ppm_setting").to_string(index=False))

print("\nTotal original records:", len(df))
print("Unique combinations:", len(unique_data))

print("\n========== DUPLICATE FREQUENCY ==========")

frequency = (
    df.groupby(["ppm_setting", "gas_value"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print(frequency.to_string(index=False))

print("\n========== GAS VALUE AND CATEGORY CHECK ==========")

df["condition"] = df["ppm_setting"].apply(
    lambda ppm: "Normal" if ppm == 0
    else "Elevated" if ppm <= 5012
    else "High"
)

print(
    pd.crosstab(df["gas_value"], df["condition"])
)

print("\nDuplicate investigation completed!")
