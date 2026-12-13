
import pandas as pd
from pathlib import Path

# Project directory
project_dir = Path(__file__).resolve().parent.parent

# Load correlation results
correlation_path = project_dir / "results" / "feature_correlations.csv"

correlations = pd.read_csv(correlation_path, index_col=0)

# Select top 10 features by absolute correlation
top_features = (
    correlations["Correlation"]
    .abs()
    .sort_values(ascending=False)
    .head(10)
    .index.tolist()
)

print("========== SELECTED FEATURES ==========")

for number, feature in enumerate(top_features, start=1):
    print(number, feature)

# Load cleaned dataset
data_path = project_dir / "results" / "friday_ddos_cleaned.csv"
df = pd.read_csv(data_path)

# Keep selected features and target label
selected_df = df[top_features + ["Label"]]

# Save selected features
output_path = project_dir / "results" / "selected_features_dataset.csv"
selected_df.to_csv(output_path, index=False)

print("\nOriginal feature count:", len(df.columns) - 1)
print("Selected feature count:", len(top_features))
print("Final dataset shape:", selected_df.shape)

print("\nSelected dataset saved at:")
print(output_path)
