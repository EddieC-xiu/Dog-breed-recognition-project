"""Run all 30 experiments.

1. Data size: A and B x 10/25/50/100% data x seeds 0, 1, 2 (no augmentation)
2. Augmentation: A and B x 100% data x seeds 0, 1, 2 (with augmentation)

Runs that already have a results file are skipped. Output of each run goes to logs/.
"""
import os, subprocess, sys, time

PY = sys.executable
SEEDS = [0, 1, 2]
FRACS = [0.1, 0.25, 0.5, 1.0]

runs = []
for method in ["A", "B"]:
    runs += [(method, False, frac, seed) for frac in FRACS for seed in SEEDS]
    runs += [(method, True, 1.0, seed) for seed in SEEDS]

os.makedirs("logs", exist_ok=True)
start = time.time()
for i, (method, aug, frac, seed) in enumerate(runs, 1):
    tag = f"{method}_aug{int(aug)}_frac{frac}_seed{seed}"
    if os.path.exists(f"results/{tag}.json"):
        print(f"[{i}/{len(runs)}] {tag} already done, skipping", flush=True)
        continue
    cmd = [PY, "train.py", "--method", method, "--train_frac", str(frac), "--seed", str(seed)]
    if aug:
        cmd.append("--augment")
    t = time.time()
    with open(f"logs/{tag}.log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    acc = [l for l in open(f"logs/{tag}.log") if l.startswith("Test accuracy")]
    print(f"[{i}/{len(runs)}] {tag}  {time.time() - t:.0f}s  {acc[0].strip() if acc else ''}", flush=True)

print(f"\nAll done in {(time.time() - start) / 60:.1f} minutes")
