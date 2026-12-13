
import pandas as pd
from pathlib import Path

# Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# Load cleaned dataset
file_path = project_dir / "results" / "friday_ddos_cleaned.csv"

print("Loading cleaned dataset...")
df = pd.read_csv(file_path)

# Convert labels into numerical values
# BENIGN = 0, DDoS = 1
df["Label_encoded"] = df["Label"].map({
    "BENIGN": 0,
    "DDoS": 1
})

# Select numerical features
numeric_df = df.select_dtypes(include="number")

# Calculate correlation with the target
correlations = numeric_df.corr()["Label_encoded"]

# Remove the target's correlation with itself
correlations = correlations.drop("Label_encoded")

# Sort by absolute correlation
correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

print("\n========== TOP 15 FEATURES ==========")
print(correlations.head(15).round(4))

# Save results
output_path = project_dir / "results" / "feature_correlations.csv"

correlations.to_csv(output_path, header=["Correlation"])

print("\nFeature correlation results saved to:")
print(output_path)
