"""Simple baselines, to check that both CNN methods beat something trivial.

1. Majority class: always predict the breed with the most training images.
2. Logistic regression on raw pixels: shrink each image to 32x32 color,
   flatten to 3,072 numbers, standardize, then fit sklearn LogisticRegression.

Same train / test split as the CNNs. Results go to figures/baselines.json.
Run:  ~/anaconda3/bin/python baseline.py
"""
import json
from collections import Counter
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from common import load_splits

SIZE = 32


def to_pixels(items):
    X = []
    for path, _ in items:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        s = min(w, h)   # center square crop, same idea as the CNN preprocessing
        img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((SIZE, SIZE))
        X.append(np.asarray(img, dtype=np.float32).ravel() / 255.0)
    return np.stack(X), np.array([y for _, y in items])


def main():
    s = load_splits()
    classes = s["classes"]
    out = {}

    # 1. majority class
    ytr = [y for _, y in s["train"]]
    yte = [y for _, y in s["test"]]
    major = Counter(ytr).most_common(1)[0][0]
    acc = accuracy_score(yte, [major] * len(yte))
    out["majority"] = dict(predicts=classes[major], test_acc=acc)
    print(f"Majority class ({classes[major]}): test acc {acc:.3f}")

    # 2. logistic regression on 32x32 pixels
    Xtr, ytr = to_pixels(s["train"])
    Xva, yva = to_pixels(s["val"])
    Xte, yte = to_pixels(s["test"])
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:          # pick regularization on the validation set
        clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
        va = clf.score(Xva, yva)
        print(f"  C={C:<6} train {clf.score(Xtr, ytr):.3f}  val {va:.3f}")
        if best is None or va > best[0]:
            best = (va, C, clf)
    va, C, clf = best
    acc = clf.score(Xte, yte)
    out["logreg_pixels"] = dict(C=C, val_acc=va, train_acc=clf.score(Xtr, ytr), test_acc=acc)
    print(f"Logistic regression on pixels (C={C}): test acc {acc:.3f}")

    json.dump(out, open("figures/baselines.json", "w"), indent=1)


if __name__ == "__main__":
    main()
