
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"
visual_dir = project_dir / "visualizations"

visual_dir.mkdir(exist_ok=True)

df = pd.read_csv(results_dir / "model_comparison.csv")

plt.figure(figsize=(8, 5))

bars = plt.bar(
    df["Model"],
    df["Accuracy (%)"]
)

plt.ylim(99.8, 100)
plt.title("Decision Tree vs Random Forest Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(
    visual_dir / "model_accuracy_comparison.png",
    dpi=300
)

plt.show()

print("Comparison graph saved successfully.")
