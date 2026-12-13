
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"

# Load training and testing data
X_train = pd.read_csv(results_dir / "X_train.csv")
X_test = pd.read_csv(results_dir / "X_test.csv")
y_train = pd.read_csv(results_dir / "y_train.csv").squeeze()
y_test = pd.read_csv(results_dir / "y_test.csv").squeeze()

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("========== RANDOM FOREST RESULTS ==========")

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
