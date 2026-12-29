import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load the existing dataset
df = pd.read_csv("combined_air_quality_data.csv")

# 2. Assign three categories
def classify_air(ppm):
    if ppm == 0:
        return "Normal"
    elif ppm <= 5012:
        return "Elevated"
    else:
        return "High"

df["condition"] = df["ppm_setting"].apply(classify_air)

# 3. Select input and output
X = df[["gas_value"]]
y = df["condition"]

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Train the model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 6. Evaluate the model
y_pred = model.predict(X_test)

print("\nMODEL EVALUATION")
print("-------------------------")

print("Training readings:", len(X_train))
print("Testing readings:", len(X_test))

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["Normal", "Elevated", "High"]
))

# 7. Save the trained model
joblib.dump(model, "indoor_air_quality_model.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")

# 8. Test sample readings
sample_readings = pd.DataFrame(
    {"gas_value": [843, 3000, 3950]}
)

predictions = model.predict(sample_readings)

print("\nSAMPLE PREDICTIONS")
for reading, prediction in zip(
    sample_readings["gas_value"],
    predictions
):
    print(f"Gas value: {reading} -> {prediction}")
