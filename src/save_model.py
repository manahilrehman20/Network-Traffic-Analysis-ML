
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

# Project paths
project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"
models_dir = project_dir / "models"

models_dir.mkdir(exist_ok=True)

# Load training data
X_train = pd.read_csv(results_dir / "X_train.csv")
y_train = pd.read_csv(results_dir / "y_train.csv").squeeze()

# Create and train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Save model and feature names together
model_data = {
    "model": model,
    "features": list(X_train.columns)
}

model_path = models_dir / "random_forest_model.pkl"

joblib.dump(model_data, model_path)

print("Random Forest model saved successfully!")
print("Model location:", model_path)
print("Number of features:", len(X_train.columns))
