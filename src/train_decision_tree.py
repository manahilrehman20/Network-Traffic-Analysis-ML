import pandas as pd
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"

# Load training and testing data
X_train = pd.read_csv(results_dir / "X_train.csv")
X_test = pd.read_csv(results_dir / "X_test.csv")
y_train = pd.read_csv(results_dir / "y_train.csv").squeeze()
y_test = pd.read_csv(results_dir / "y_test.csv").squeeze()

# Create Decision Tree model
model = DecisionTreeClassifier(
    random_state=42,
    max_depth=10
)

# Train the model
model.fit(X_train, y_train)

# Predict test results
y_pred = model.predict(X_test)

# Evaluate model
print("========== DECISION TREE RESULTS ==========")

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))