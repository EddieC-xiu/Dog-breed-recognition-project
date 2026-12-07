"""Read all results/ files and make figures 1-4 and figures/summary.md."""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

COLOR = {"A": "#2a78d6", "B": "#eb6834"}          # A blue, B orange
NAME = {"A": "A: Transfer learning (MobileNetV2)", "B": "B: CNN from scratch"}
SHORT = {"A": "A: Transfer", "B": "B: Scratch"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e0"
BLUE_RAMP = ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load():
    runs = defaultdict(list)   # (method, aug, frac) -> list of results
    for f in glob.glob("results/*.json"):
        r = json.load(open(f))
        a = r["args"]
        runs[(a["method"], a["augment"], a["train_frac"])].append(r)
    return runs


def stats(rs, key="test_acc"):
    v = np.array([r[key] for r in rs]) * 100
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)


def fig_data_size(runs):
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for m in "AB":
        pts = sorted((k[2], runs[k]) for k in runs if k[0] == m and not k[1])
        if not pts:
            continue
        n = [np.mean([r["n_train"] for r in rs]) for _, rs in pts]
        mu, sd = zip(*[stats(rs)[:2] for _, rs in pts])
        ax.errorbar(n, mu, yerr=sd, color=COLOR[m], lw=2, marker="o", ms=7,
                    capsize=4, elinewidth=1.5, label=NAME[m])
        ax.annotate(f"{mu[-1]:.1f}%", (n[-1], mu[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.axhline(10, color=MUTED, lw=1, ls="--")
    ax.text(130, 11.5, "chance (10%)", color=MUTED, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([126, 314, 629, 1258])
    ax.set_xticklabels(["126\n(10%)", "314\n(25%)", "629\n(50%)", "1258\n(100%)"])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_xlabel("Training images (fraction of training set)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Test accuracy vs. training set size (mean ± std, 3 seeds)", color=INK, loc="left")
    ax.legend(loc="upper left")
    fig.savefig("figures/fig1_data_size.png")
    plt.close(fig)


def fig_augmentation(runs):
    fig, ax = plt.subplots(figsize=(5, 4))
    for m in "AB":
        if (m, False, 1.0) not in runs or (m, True, 1.0) not in runs:
            continue
        mu, sd = zip(*[stats(runs[(m, aug, 1.0)])[:2] for aug in (False, True)])
        ax.errorbar([0, 1], mu, yerr=sd, color=COLOR[m], lw=2, marker="o", ms=8,
                    capsize=4, elinewidth=1.5, label=NAME[m])
        for x, v in zip([0, 1], mu):
            ax.annotate(f"{v:.1f}%", (x, v), xytext=(-12 if x == 0 else 12, 0),
                        textcoords="offset points", va="center",
                        ha="right" if x == 0 else "left", color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No augmentation", "With augmentation"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Effect of data augmentation (100% data, 3 seeds)", color=INK, loc="left")
    ax.legend(loc="lower center")
    fig.savefig("figures/fig2_augmentation.png")
    plt.close(fig)


def fig_training_curves(runs):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, m in zip(axes, "AB"):
        rs = [r for r in runs.get((m, False, 1.0), []) if r["args"]["seed"] == 0]
        if not rs:
            continue
        h = rs[0]["history"]
        ep = [e["epoch"] for e in h]
        ax.plot(ep, [e["train_acc"] * 100 for e in h], color=COLOR[m], lw=2, ls="--", label="train")
        ax.plot(ep, [e["val_acc"] * 100 for e in h], color=COLOR[m], lw=2, label="validation")
        b = rs[0]["best_epoch"]
        ax.axvline(b, color=MUTED, lw=1, ls=":")
        late = b > 0.6 * len(ep)
        ax.text(b, 97, f"best epoch {b} " if late else f" best epoch {b}", color=MUTED,
                fontsize=9, ha="right" if late else "left", va="top")
        ax.set_title(NAME[m], color=INK, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 100)
        ax.legend(loc="lower right" if m == "A" else "upper left")
    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle("Train vs. validation accuracy (seed 0, no augmentation)", x=0.06, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig("figures/fig3_training_curves.png")
    plt.close(fig)


def fig_confusion(runs):
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), constrained_layout=True)
    for ax, m in zip(axes, "AB"):
        rs = runs.get((m, False, 1.0), [])
        if not rs:
            continue
        classes = rs[0]["classes"]
        cm = np.sum([np.array(r["confusion_matrix"]) for r in rs], axis=0).astype(float)
        cm = cm / cm.sum(1, keepdims=True)      # each row sums to 1
        im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j] >= 0.05:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes if m == "A" else [], fontsize=8)
        ax.grid(False)
        ax.set_xlabel("Predicted breed")
        ax.set_title(f"{SHORT[m]} ({len(rs)} seeds pooled)", color=INK, loc="left")
    axes[0].set_ylabel("True breed")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Fraction of true breed")
    fig.savefig("figures/fig4_confusion.png")
    plt.close(fig)


def summary(runs):
    lines = ["| Method | Augment | Train frac | Train imgs | Test acc (%) | Macro recall (%) | Best epoch | Train time (s) | Seeds |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(runs):
        rs = runs[k]
        mu, sd, n = stats(rs)
        rec = np.mean([np.mean(r["test_recall"]) for r in rs]) * 100
        lines.append(f"| {k[0]} | {'yes' if k[1] else 'no'} | {k[2]} | {rs[0]['n_train']} | "
                     f"{mu:.1f} ± {sd:.1f} | {rec:.1f} | {np.mean([r['best_epoch'] for r in rs]):.0f} | "
                     f"{np.mean([r['train_time_s'] for r in rs]):.0f} | {n} |")
    text = "\n".join(lines)
    open("figures/summary.md", "w").write(text + "\n")
    print(text)

    # most common confusions (100% data, no augmentation, seeds combined)
    for m in "AB":
        rs = runs.get((m, False, 1.0), [])
        if not rs:
            continue
        c = rs[0]["classes"]
        cm = np.sum([np.array(r["confusion_matrix"]) for r in rs], axis=0)
        pairs = sorted(((cm[i, j], c[i], c[j]) for i in range(len(c)) for j in range(len(c)) if i != j), reverse=True)[:5]
        print(f"\nMethod {m} most common mistakes ({len(rs)} seeds):")
        for n, a, b in pairs:
            print(f"  {n:3d}  {a} -> {b}")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    runs = load()
    fig_data_size(runs)
    fig_augmentation(runs)
    fig_training_curves(runs)
    fig_confusion(runs)
    summary(runs)
    print("\nSaved figures to figures/")
