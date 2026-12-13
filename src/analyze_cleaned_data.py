
import pandas as pd
from pathlib import Path

# Locate the project directory
project_dir = Path(__file__).resolve().parent.parent

# Load the cleaned dataset
file_path = project_dir / "results" / "friday_ddos_cleaned.csv"

print("Loading cleaned dataset...")
df = pd.read_csv(file_path)

# 1. Basic dataset information
print("\n========== DATASET OVERVIEW ==========")
print("Total records:", len(df))
print("Total features:", len(df.columns) - 1)

# 2. Traffic class distribution
print("\n========== TRAFFIC DISTRIBUTION ==========")
print(df["Label"].value_counts())

print("\nTraffic percentages:")
print((df["Label"].value_counts(normalize=True) * 100).round(2))

# 3. Select important network traffic features
selected_features = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s"
]

# 4. Calculate descriptive statistics
print("\n========== FEATURE STATISTICS ==========")

for feature in selected_features:
    print(f"\nFeature: {feature}")
    print(df[feature].describe().round(2))

# 5. Compare BENIGN and DDoS traffic
print("\n========== COMPARISON BY TRAFFIC CLASS ==========")

comparison = df.groupby("Label")[selected_features].mean().round(2)

print(comparison)

# 6. Save comparison results
output_path = project_dir / "results" / "traffic_feature_comparison.csv"

comparison.to_csv(output_path)

print("\nComparison saved to:", output_path)
