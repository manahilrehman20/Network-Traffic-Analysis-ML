
import pandas as pd
from pathlib import Path

# Locate dataset
project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "dataset" / "MachineLearningCVE"

file_path = dataset_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

df = pd.read_csv(file_path, low_memory=False)
df.columns = df.columns.str.strip()

print("========== SUSPICIOUS RECORD ANALYSIS ==========")

# Features requiring investigation
features = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Min",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "Label"
]

# 1. Inspect negative flow duration records
print("\n1. NEGATIVE FLOW DURATION RECORDS")

print(
    df.loc[df["Flow Duration"] < 0, features].to_string()
)

# 2. Inspect negative IAT values
print("\n2. NEGATIVE IAT RECORDS")

iat_features = [
    "Flow IAT Min",
    "Fwd IAT Min"
]

for column in iat_features:
    print(f"\n{column}")

    print(
        df.loc[df[column] < 0, [column, "Flow Duration", "Label"]]
        .value_counts()
        .head(15)
    )

# 3. Investigate TCP window sentinel values
print("\n3. TCP WINDOW -1 VALUES")

for column in ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]:
    print(f"\n{column}")

    print("Count:", (df[column] == -1).sum())

    print("Labels:")
    print(df.loc[df[column] == -1, "Label"].value_counts())

# 4. Check duplicate distribution
print("\n4. DUPLICATE DISTRIBUTION")

duplicates = df.loc[df.duplicated()]

print(duplicates["Label"].value_counts())

print("\n========== INVESTIGATION COMPLETED ==========")
