
from pathlib import Path
from collections import Counter
from sklearn.model_selection import GroupShuffleSplit
import shutil
import re

# Original extracted dataset
SOURCE_DIR = Path("dataset/raw")

# New folders for machine learning
OUTPUT_DIR = Path("dataset/split")

CLASSES = ["10", "50", "100", "200"]

# Find only images extracted using XML bounding boxes
records = []

for label in CLASSES:
    folder = SOURCE_DIR / label

    for image_path in folder.glob("*_object_*.jpg"):
        # Remove object number to identify original photograph
        group = re.sub(r"_object_\d+$", "", image_path.stem)

        records.append({
            "path": image_path,
            "label": label,
            "group": group
        })

if not records:
    raise ValueError("No extracted images found. Check dataset/raw.")

# Do not overwrite an existing split
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        "dataset/split is not empty. "
        "Please check it before running this script again."
    )

# Group by original photograph
groups = [record["group"] for record in records]

# First: 70% training, 30% remaining
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_indices, remaining_indices = next(
    split1.split(records, groups=groups)
)

# Second: divide remaining data into 15% validation and 15% testing
remaining_records = [records[i] for i in remaining_indices]
remaining_groups = [groups[i] for i in remaining_indices]

split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

validation_indices, test_indices = next(
    split2.split(remaining_records, groups=remaining_groups)
)

train_records = [records[i] for i in train_indices]
validation_records = [
    remaining_records[i] for i in validation_indices
]
test_records = [
    remaining_records[i] for i in test_indices
]

# Copy images into their respective folders
datasets = {
    "train": train_records,
    "validation": validation_records,
    "test": test_records
}

for split_name, split_records in datasets.items():
    for record in split_records:
        destination = (
            OUTPUT_DIR / split_name /
            record["label"] / record["path"].name
        )

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(record["path"], destination)

# Display report
print("\n========== DATASET SPLIT REPORT ==========")

for split_name, split_records in datasets.items():
    counts = Counter(record["label"] for record in split_records)

    print(f"\n{split_name.upper()}: {len(split_records)} images")

    for label in CLASSES:
        print(f"{label} Birr: {counts[label]}")

print("\nTotal images:", len(records))
print("Output folder:", OUTPUT_DIR)
print("Original photographs kept together: YES")
