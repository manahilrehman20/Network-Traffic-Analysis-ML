
import pandas as pd
import numpy as np
from pathlib import Path

# Locate dataset
project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "dataset" / "MachineLearningCVE"

file_path = dataset_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

df = pd.read_csv(file_path, low_memory=False)
df.columns = df.columns.str.strip()

numeric_df = df.select_dtypes(include=np.number)

print("========== DETAILED DATA INVESTIGATION ==========")

# 1. Investigate negative values
print("\n1. NEGATIVE VALUES BY COLUMN")

for column in numeric_df.columns:
    negative_values = numeric_df.loc[numeric_df[column] < 0, column]

    if not negative_values.empty:
        print(f"\n{column}")
        print(negative_values.value_counts().to_dict())

# 2. Count rows containing negative values
negative_rows = (numeric_df < 0).any(axis=1)

print("\nTotal rows containing negative values:", negative_rows.sum())

# 3. Investigate missing and infinite values
missing_rows = df.isnull().any(axis=1)
infinite_rows = np.isinf(numeric_df).any(axis=1)

print("\n2. MISSING AND INFINITE VALUES")
print("Rows with missing values:", missing_rows.sum())
print("Rows with infinite values:", infinite_rows.sum())

# Display affected records
affected_rows = df.loc[missing_rows | infinite_rows]

print("\nAffected records (first 10):")
print(affected_rows[["Flow Bytes/s", "Flow Packets/s", "Label"]].head(10))

# 4. Investigate duplicates
print("\n3. DUPLICATE RECORD INVESTIGATION")

duplicate_mask = df.duplicated()

print("Duplicate rows:", duplicate_mask.sum())

print("\nLabels among duplicate rows:")
print(df.loc[duplicate_mask, "Label"].value_counts())

# 5. Compare negative values by traffic class
print("\n4. NEGATIVE VALUES BY TRAFFIC CLASS")

for column in numeric_df.columns:
    if (numeric_df[column] < 0).any():
        print(f"\n{column}")
        print(
            df.loc[df[column] < 0]
            .groupby("Label")
            .size()
        )

print("\n========== INVESTIGATION COMPLETED ==========")
