
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Locate project directories
project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "dataset" / "MachineLearningCVE"
results_dir = project_dir / "results"

# Create results folder if it doesn't exist
results_dir.mkdir(exist_ok=True)

file_path = dataset_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

# 2. Load original dataset
print("Loading original dataset...")
df = pd.read_csv(file_path, low_memory=False)

# Clean column names
df.columns = df.columns.str.strip()

original_rows = len(df)

print("Original records:", original_rows)

# 3. Remove records with negative flow duration
invalid_duration = df["Flow Duration"] < 0
removed_duration = int(invalid_duration.sum())

df = df.loc[~invalid_duration].copy()

# 4. Replace infinite values with NaN
numeric_columns = df.select_dtypes(include=np.number).columns

infinite_count = int(
    np.isinf(df[numeric_columns]).sum().sum()
)

df[numeric_columns] = df[numeric_columns].replace(
    [np.inf, -np.inf], np.nan
)

# 5. Replace negative rate values with NaN
rate_columns = ["Flow Bytes/s", "Flow Packets/s"]

negative_rates = 0

for column in rate_columns:
    mask = df[column] < 0
    negative_rates += int(mask.sum())
    df.loc[mask, column] = np.nan

# 6. Replace negative inter-arrival times with NaN
iat_columns = [
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min"
]

negative_iat = 0

for column in iat_columns:
    mask = df[column] < 0
    negative_iat += int(mask.sum())
    df.loc[mask, column] = np.nan

# 7. Remove exact duplicate records
duplicates = int(df.duplicated().sum())

df = df.drop_duplicates().copy()

# 8. Handle remaining missing numerical values
numeric_columns = df.select_dtypes(include=np.number).columns

missing_before = int(df[numeric_columns].isnull().sum().sum())

for column in numeric_columns:
    median_value = df[column].median()

    if pd.notna(median_value):
        df[column] = df[column].fillna(median_value)

# 9. Save cleaned dataset
output_path = results_dir / "friday_ddos_cleaned.csv"

df.to_csv(output_path, index=False)

# 10. Generate cleaning report
report = [
    "========== DATA CLEANING REPORT ==========",
    f"Original records: {original_rows}",
    f"Records removed (negative duration): {removed_duration}",
    f"Infinite values replaced: {infinite_count}",
    f"Negative rate values replaced: {negative_rates}",
    f"Negative IAT values replaced: {negative_iat}",
    f"Duplicate records removed: {duplicates}",
    f"Missing numerical values handled: {missing_before}",
    f"Final records: {len(df)}",
    f"Final columns: {len(df.columns)}",
    f"Remaining missing values: {df.isnull().sum().sum()}",
    f"Output file: {output_path}"
]

report_text = "\n".join(report)

print("\n" + report_text)

report_path = results_dir / "cleaning_report.txt"
report_path.write_text(report_text, encoding="utf-8")

print("\nCleaned dataset saved successfully!")
