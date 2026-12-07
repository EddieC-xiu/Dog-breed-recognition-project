"""Make a fixed 70/15/15 train/val/test split and save it to splits.json.
Both methods use this file, so they are tested on the same images."""
import json, os
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
SEED = 0

classes = sorted(c for c in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, c)))

paths, labels = [], []
for label, c in enumerate(classes):
    for f in sorted(os.listdir(os.path.join(DATA_DIR, c))):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append(os.path.join(DATA_DIR, c, f))
            labels.append(label)

# 15% test first, then 15% (of the total) val; stratify keeps the breed ratio
trval_p, test_p, trval_y, test_y = train_test_split(
    paths, labels, test_size=0.15, stratify=labels, random_state=SEED)
train_p, val_p, train_y, val_y = train_test_split(
    trval_p, trval_y, test_size=0.15 / 0.85, stratify=trval_y, random_state=SEED)

splits = {
    "classes": classes,
    "train": list(zip(train_p, train_y)),
    "val": list(zip(val_p, val_y)),
    "test": list(zip(test_p, test_y)),
}
with open("splits.json", "w") as f:
    json.dump(splits, f, indent=1)

print(f"{len(classes)} breeds: {classes}")
for name in ["train", "val", "test"]:
    print(f"{name:5s}: {len(splits[name])} images")
