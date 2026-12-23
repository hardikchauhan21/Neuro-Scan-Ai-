import os

import cv2
import pandas as pd

# -----------------------------
# Configuration
# -----------------------------
SIZE = 224

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

brain_root = os.path.join(BASE, "Datasets", "brisc2025", "classification_task")
busi_root = os.path.join(BASE, "Datasets", "Dataset_BUSI_with_GT")
output_root = os.path.join(BASE, "merged_dataset")

print("=" * 50)
print("BASE:", BASE)
print("Brain root:", brain_root)
print("BUSI root:", busi_root)
print("Output root:", output_root)
print("=" * 50)

labels = []

# -----------------------------
# Create output folders
# -----------------------------
for split in ["train", "test"]:
    for organ in ["brain", "breast"]:
        for cls in ["tumor", "normal"]:
            os.makedirs(
                os.path.join(output_root, split, organ, cls),
                exist_ok=True
            )

# -----------------------------
# Brain Dataset
# -----------------------------
brain_classes = {
    "glioma": "tumor",
    "meningioma": "tumor",
    "pituitary": "tumor",
    "no_tumor": "normal"
}

print("Processing BRISC dataset...")

for split in ["train", "test"]:

    for folder, label_name in brain_classes.items():

        src = os.path.join(brain_root, split, folder)

        if not os.path.exists(src):
            continue

        dst = os.path.join(output_root, split, "brain", label_name)

        for file in os.listdir(src):

            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img = cv2.imread(os.path.join(src, file), cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            img = cv2.resize(img, (SIZE, SIZE))

            new_name = "brain_" + file.split(".")[0] + ".png"

            cv2.imwrite(os.path.join(dst, new_name), img)

            labels.append([
                split,
                new_name,
                1 if label_name == "tumor" else 0,
                "brain"
            ])

# -----------------------------
# BUSI Dataset
# -----------------------------
busi_classes = {
    "benign": "tumor",
    "malignant": "tumor",
    "normal": "normal"
}

print("Processing BUSI dataset...")

for folder, label_name in busi_classes.items():

    src = os.path.join(busi_root, folder)

    if not os.path.exists(src):
        continue

    files = []

    for file in os.listdir(src):

        if "_mask" in file:
            continue

        if file.lower().endswith(".png"):
            files.append(file)

    files.sort()

    split_point = int(0.8 * len(files))

    train_files = files[:split_point]
    test_files = files[split_point:]

    for split, current_files in [
        ("train", train_files),
        ("test", test_files)
    ]:

        dst = os.path.join(output_root, split, "breast", label_name)

        for file in current_files:

            img = cv2.imread(os.path.join(src, file), cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            img = cv2.resize(img, (SIZE, SIZE))

            new_name = "breast_" + file

            cv2.imwrite(os.path.join(dst, new_name), img)

            labels.append([
                split,
                new_name,
                1 if label_name == "tumor" else 0,
                "breast"
            ])

# -----------------------------
# Save labels.csv
# -----------------------------
df = pd.DataFrame(
    labels,
    columns=["split", "image", "label", "organ"]
)

df.to_csv(
    os.path.join(output_root, "labels.csv"),
    index=False
)

print("\nDataset merged successfully!")
print(f"Total images: {len(df)}")
print(f"Saved to: {output_root}")