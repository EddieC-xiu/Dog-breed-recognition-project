"""Error analysis on the full-data, no-augmentation runs (3 seeds).
Makes figures 5-6 and figures/confusion_summary.md.
test_preds in results/*.json are in the same order as the test list in splits.json."""
import json
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from analyze import COLOR, NAME, INK, MUTED
from common import load_splits

SEEDS = [0, 1, 2]
GROUPS = {   # breeds that look alike
    "Spitz / sled dogs": {"Siberian_husky", "malamute", "Eskimo_dog"},
    "Small long-haired": {"Shih-Tzu", "Lhasa"},
    "Small terriers": {"Norfolk_terrier", "Norwich_terrier"},
    "Retrievers": {"golden_retriever", "Labrador_retriever"},
}


def load(method):
    return [json.load(open(f"results/{method}_aug0_frac1.0_seed{s}.json")) for s in SEEDS]


def group_of(breed):
    return next((g for g, members in GROUPS.items() if breed in members), None)


def fig_recall(res, classes):
    rec = {m: np.array([r["test_recall"] for r in res[m]]) * 100 for m in "AB"}
    order = np.argsort(rec["A"].mean(0))            # sort by A's recall
    y = np.arange(len(classes))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7, 5))
    for k, m in enumerate("AB"):
        mu, sd = rec[m].mean(0)[order], rec[m].std(0, ddof=1)[order]
        ax.barh(y + (h / 2 if m == "A" else -h / 2), mu, height=h - 0.04, xerr=sd,
                color=COLOR[m], label=NAME[m], error_kw=dict(ecolor=MUTED, lw=1, capsize=2))
    ax.set_yticks(y)
    ax.set_yticklabels([classes[i] for i in order])
    ax.set_xlim(0, 105)
    ax.set_xlabel("Recall on test set (%)  — mean ± std over 3 seeds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Per-breed recall (100% data, no augmentation)", color=INK, loc="left")
    ax.legend(loc="lower right")
    fig.savefig("figures/fig5_per_breed_recall.png")
    plt.close(fig)


def thumb(path, size=200):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size))


def fig_examples(r, test, classes, n_pairs=4, n_ex=3):
    """Each row: 3 images of one common mistake + 1 real image of the predicted breed."""
    preds, labels = r["test_preds"], r["test_labels"]
    pairs = Counter((t, p) for t, p in zip(labels, preds) if t != p).most_common(n_pairs)
    fig, axes = plt.subplots(n_pairs, n_ex + 1, figsize=(2.3 * (n_ex + 1), 2.6 * n_pairs))
    for row, ((t, p), cnt) in enumerate(pairs):
        wrong = [i for i, (y, q) in enumerate(zip(labels, preds)) if y == t and q == p][:n_ex]
        ref = next(i for i, (y, q) in enumerate(zip(labels, preds)) if y == p and q == p)
        for col in range(n_ex + 1):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(wrong):
                ax.imshow(thumb(test[wrong[col]][0]))
                ax.set_title(f"true: {classes[t]}\npred: {classes[p]}", fontsize=8, color=INK)
            elif col == n_ex:
                ax.imshow(thumb(test[ref][0]))
                ax.set_title(f"reference:\na real {classes[p]}", fontsize=8, color=MUTED)
        axes[row, 0].text(-0.08, 0.5, f"{cnt} errors", transform=axes[row, 0].transAxes,
                          rotation=90, ha="right", va="center", fontsize=9, color=MUTED)
    fig.suptitle("Method A: most frequent mistakes (seed 0), with a correct example of the predicted breed",
                 x=0.02, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig("figures/fig6_misclassified_examples.png")
    plt.close(fig)


def main():
    s = load_splits()
    classes, test = s["classes"], s["test"]
    res = {m: load(m) for m in "AB"}
    out = []

    # 1. how many errors stay inside a look-alike group
    out.append("## Share of errors that stay inside a look-alike group\n")
    out.append("| Method | Total errors (3 seeds) | Inside a look-alike group | Share |")
    out.append("|---|---|---|---|")
    for m in "AB":
        tot = inside = 0
        for r in res[m]:
            for t, p in zip(r["test_labels"], r["test_preds"]):
                if t != p:
                    tot += 1
                    g = group_of(classes[t])
                    inside += g is not None and g == group_of(classes[p])
        out.append(f"| {m} | {tot} | {inside} | {inside / tot:.0%} |")

    # 2. accuracy if a mistake inside the same group counts as correct
    out.append("\n## Method A: accuracy if look-alike breeds were merged\n")
    accs = []
    for r in res["A"]:
        ok = [t == p or (group_of(classes[t]) and group_of(classes[t]) == group_of(classes[p]))
              for t, p in zip(r["test_labels"], r["test_preds"])]
        accs.append(np.mean(ok) * 100)
    exact = np.mean([r["test_acc"] for r in res["A"]]) * 100
    out.append(f"Exact breed accuracy {exact:.1f}% → group-level accuracy {np.mean(accs):.1f}%")

    # 3. "hard images": wrong in all 3 seeds of A
    wrong_all = [i for i in range(len(test))
                 if all(r["test_preds"][i] != r["test_labels"][i] for r in res["A"])]
    wrong_any = [i for i in range(len(test))
                 if any(r["test_preds"][i] != r["test_labels"][i] for r in res["A"])]
    b_also = sum(all(r["test_preds"][i] != r["test_labels"][i] for r in res["B"]) for i in wrong_all)
    out.append("\n## Consistency of method A's errors\n")
    out.append(f"- Test images wrong in at least one seed: {len(wrong_any)} / {len(test)}")
    out.append(f"- Wrong in all 3 seeds (\"hard images\"): {len(wrong_all)}")
    out.append(f"- Of those hard images, also wrong in all 3 seeds of B: {b_also}")
    hard = Counter(classes[test[i][1]] for i in wrong_all).most_common()
    out.append("- Hard images by true breed: " + ", ".join(f"{b} {n}" for b, n in hard))

    # 4. recall per breed
    out.append("\n## Per-breed recall (%), mean over 3 seeds\n")
    out.append("| Breed | A | B | Look-alike group |")
    out.append("|---|---|---|---|")
    ra = np.mean([r["test_recall"] for r in res["A"]], 0) * 100
    rb = np.mean([r["test_recall"] for r in res["B"]], 0) * 100
    for i in np.argsort(ra):
        out.append(f"| {classes[i]} | {ra[i]:.0f} | {rb[i]:.0f} | {group_of(classes[i]) or '-'} |")

    text = "\n".join(out)
    open("figures/confusion_summary.md", "w").write(text + "\n")
    print(text)

    fig_recall(res, classes)
    fig_examples(res["A"][0], test, classes)
    print("\nSaved figures to figures/")


if __name__ == "__main__":
    main()
