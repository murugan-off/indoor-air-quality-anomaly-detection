import joblib

# Load the existing trained model
model = joblib.load("indoor_air_quality_model.pkl")

print("========== MODEL INFORMATION ==========")

# Identify the algorithm
print("\nModel Type:")
print(type(model).__name__)

# Display model details
print("\nModel Details:")
print(model)

# Check expected input features
if hasattr(model, "n_features_in_"):
    print("\nNumber of Input Features:")
    print(model.n_features_in_)

if hasattr(model, "feature_names_in_"):
    print("\nExpected Feature Names:")
    print(model.feature_names_in_)

# Check available classes
if hasattr(model, "classes_"):
    print("\nPrediction Classes:")
    print(model.classes_)

print("\nModel inspection completed!")
