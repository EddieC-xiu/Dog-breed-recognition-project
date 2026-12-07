"""Data loading and preprocessing shared by both methods."""
import json
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet stats

# val / test (and training without augmentation)
plain_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# training with augmentation
aug_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class DogDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items          # list of (path, label)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label


def load_splits(path="splits.json"):
    with open(path) as f:
        return json.load(f)


def subsample(items, frac, seed):
    """Keep `frac` of the images of each breed (for the data size experiment)."""
    if frac >= 1.0:
        return items
    rng = np.random.default_rng(seed)
    by_class = {}
    for p, y in items:
        by_class.setdefault(y, []).append((p, y))
    out = []
    for group in by_class.values():
        idx = rng.permutation(len(group))[: max(1, round(frac * len(group)))]
        out += [group[i] for i in idx]
    return out


def get_loaders(augment=False, train_frac=1.0, seed=0, batch_size=32, num_workers=4):
    s = load_splits()
    train_items = subsample(s["train"], train_frac, seed)
    mk = lambda items, tf, shuffle: DataLoader(
        DogDataset(items, tf), batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, persistent_workers=num_workers > 0)
    return (mk(train_items, aug_tf if augment else plain_tf, True),
            mk(s["val"], plain_tf, False),
            mk(s["test"], plain_tf, False),   # not shuffled, so preds line up with splits.json
            s["classes"])


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
