import pandas as pd
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent

file_path = project_dir / "results" / "friday_ddos_cleaned.csv"

df = pd.read_csv(file_path)

print("CLEANED DATASET VERIFICATION")

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nTraffic labels:")
print(df["Label"].value_counts())

print("\nData types:")
print(df.dtypes.value_counts())