
import pandas as pd
from pathlib import Path

# Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# Dataset location
dataset_dir = project_dir / "dataset" / "MachineLearningCVE"

file_path = dataset_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

print("Loading dataset...")

# Load complete CSV file
df = pd.read_csv(file_path, low_memory=False)

print("\nDataset loaded successfully!")

# Clean column names
df.columns = df.columns.str.strip()

# 1. Dataset dimensions
print("\n========== DATASET DIMENSIONS ==========")
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

# 2. Dataset information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 3. Check labels
print("\n========== TRAFFIC LABELS ==========")
print(df["Label"].value_counts())

# 4. Label percentages
print("\n========== LABEL PERCENTAGES ==========")
print(df["Label"].value_counts(normalize=True) * 100)

# 5. Missing values
print("\n========== MISSING VALUES ==========")
print("Total missing values:", df.isnull().sum().sum())

# 6. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe().T)

