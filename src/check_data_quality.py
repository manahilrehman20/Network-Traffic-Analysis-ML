
import pandas as pd
import numpy as np
from pathlib import Path

# Locate project directory
project_dir = Path(__file__).resolve().parent.parent

# Dataset location
dataset_dir = project_dir / "dataset" / "MachineLearningCVE"

file_path = dataset_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

# Load dataset
df = pd.read_csv(file_path, low_memory=False)

# Clean column names
df.columns = df.columns.str.strip()

print("========== DATA QUALITY INSPECTION ==========")

# 1. Check missing values
print("\n1. MISSING VALUES")

missing = df.isnull().sum()
print(missing[missing > 0])

# 2. Check infinite values
print("\n2. INFINITE VALUES")

numeric_df = df.select_dtypes(include=np.number)

infinite = np.isinf(numeric_df).sum()

print(infinite[infinite > 0])

# 3. Check duplicate records
print("\n3. DUPLICATE RECORDS")

duplicates = df.duplicated().sum()

print("Total duplicate rows:", duplicates)

# 4. Check negative values
print("\n4. NEGATIVE VALUES")

negative = (numeric_df < 0).sum()

print(negative[negative > 0])

# 5. Check data types
print("\n5. DATA TYPES")

print(df.dtypes.value_counts())

print("\n========== INSPECTION COMPLETED ==========")
