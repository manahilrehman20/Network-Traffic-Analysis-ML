import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

project_dir = Path(__file__).resolve().parent.parent

data_path = project_dir / "results" / "selected_features_dataset.csv"
df = pd.read_csv(data_path)

# Separate input features and target
X = df.drop("Label", axis=1)
y = df["Label"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("========== DATA SPLIT REPORT ==========")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training features:", X_train.shape[1])
print("Testing features:", X_test.shape[1])

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

# Save the split datasets
X_train.to_csv(project_dir / "results" / "X_train.csv", index=False)
X_test.to_csv(project_dir / "results" / "X_test.csv", index=False)
y_train.to_csv(project_dir / "results" / "y_train.csv", index=False)
y_test.to_csv(project_dir / "results" / "y_test.csv", index=False)

print("\nAll four files saved successfully.")