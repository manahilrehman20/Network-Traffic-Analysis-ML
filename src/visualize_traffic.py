
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate project folders
project_dir = Path(__file__).resolve().parent.parent
file_path = project_dir / "results" / "friday_ddos_cleaned.csv"
output_dir = project_dir / "visualizations"
output_dir.mkdir(exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(file_path)

# 1. Traffic class distribution
traffic_counts = df["Label"].value_counts()

plt.figure(figsize=(7, 5))
traffic_counts.plot(kind="bar")

plt.title("Distribution of Network Traffic")
plt.xlabel("Traffic Class")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(output_dir / "traffic_distribution.png")
plt.show()


# 2. Compare median feature values
features = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s"
]

median_comparison = df.groupby("Label")[features].median()

print("\n========== MEDIAN COMPARISON ==========")
print(median_comparison.round(2))

median_comparison.to_csv(
    project_dir / "results" / "traffic_feature_medians.csv"
)


# 3. Visualize feature distributions by traffic class
for feature in features:

    plt.figure(figsize=(8, 5))

    for label in ["BENIGN", "DDoS"]:
        values = df.loc[df["Label"] == label, feature]

        # Log transformation reduces the effect of extreme values
        transformed_values = values.apply(lambda x: __import__("math").log1p(x))

        plt.boxplot(
            transformed_values,
            positions=[["BENIGN", "DDoS"].index(label)],
            widths=0.5,
            tick_labels=[label]
        )

    plt.title(f"{feature}: BENIGN vs DDoS")
    plt.xlabel("Traffic Class")
    plt.ylabel("Log-transformed value")
    plt.tight_layout()

    safe_name = feature.replace("/", "_").replace(" ", "_")
    plt.savefig(output_dir / f"{safe_name}_comparison.png")
    plt.show()

print("\nVisualizations saved successfully!")
