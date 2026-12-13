
from pathlib import Path

# Locate the main project directory
project_dir = Path(__file__).resolve().parent.parent

# Locate the dataset folder
dataset_dir = project_dir / "dataset"

print("PROJECT DIRECTORY:", project_dir)
print("\nSEARCHING FOR CSV FILES...\n")

# Find CSV files in all subfolders
csv_files = [
    file for file in dataset_dir.rglob("*")
    if file.is_file() and file.suffix.lower() == ".csv"
]

# Display results
if csv_files:
    print(f"Total CSV files found: {len(csv_files)}")

    for number, file in enumerate(csv_files, start=1):
        size_mb = file.stat().st_size / (1024 * 1024)

        print(f"\n{number}. {file.name}")
        print(f"   Location: {file}")
        print(f"   Size: {size_mb:.2f} MB")

else:
    print("No CSV files found!")
    print("Check your dataset folder location.")
