import pandas as pd

# Load original training dataset
df = pd.read_csv("combined_air_quality_data.csv")

print("========== DATASET OVERVIEW ==========")

print("\nTotal records:", len(df))
print("Total columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head())

# Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# Check category distribution
print("\n========== CATEGORY DISTRIBUTION ==========")

df["condition"] = df["ppm_setting"].apply(
    lambda ppm: "Normal" if ppm == 0
    else "Elevated" if ppm <= 5012
    else "High"
)

print(df["condition"].value_counts())

# Check numerical statistics
print("\n========== NUMERICAL SUMMARY ==========")
print(df[["gas_value", "ppm_setting"]].describe())

# Compare gas readings across categories
print("\n========== GAS VALUE BY CATEGORY ==========")
print(df.groupby("condition")["gas_value"].describe())

print("\nDataset inspection completed!")
