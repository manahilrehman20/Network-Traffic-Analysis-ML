
import pandas as pd
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"

data = {
    "Model": ["Decision Tree", "Random Forest"],
    "Accuracy (%)": [99.95, 99.96],
    "Correct Predictions": [44601, 44603],
    "Incorrect Predictions": [21, 19],
    "False DDoS Alarms": [3, 3],
    "Missed DDoS": [18, 16]
}

df = pd.DataFrame(data)

print("========== MODEL COMPARISON ==========")
print(df.to_string(index=False))

df.to_csv(results_dir / "model_comparison.csv", index=False)

print("\nComparison saved successfully.")
