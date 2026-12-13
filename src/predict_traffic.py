
import joblib
import pandas as pd
from pathlib import Path

# Find project folder
project_dir = Path(__file__).resolve().parent.parent

# Load saved model
model_path = project_dir / "models" / "random_forest_model.pkl"
model_data = joblib.load(model_path)

model = model_data["model"]
features = model_data["features"]

print("====================================")
print("     NETWORK TRAFFIC PREDICTION")
print("====================================")

# Collect input values
input_values = []

for feature in features:
    while True:
        try:
            value = float(input(f"Enter {feature}: "))
            input_values.append(value)
            break
        except ValueError:
            print("Please enter a valid number.")

# Prepare input for prediction
input_data = pd.DataFrame(
    [input_values],
    columns=features
)

# Predict traffic category
prediction = model.predict(input_data)[0]

print("\n========== PREDICTION RESULT ==========")

if prediction == "BENIGN":
    print("Traffic Classification: BENIGN")
    print("Status: Normal Traffic")
else:
    print("Traffic Classification: DDoS")
    print("Status: Potential DDoS Traffic")

print("======================================")
