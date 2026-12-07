# Dog Breed Recognition: Transfer Learning vs. Training from Scratch

CS 349 Machine Learning final project. I compare two ways to classify 10 dog breeds from the
Stanford Dogs dataset:

- **Method A:** transfer learning with a pretrained MobileNetV2 (only the last layer is trained)
- **Method B:** a small CNN trained from scratch

Main result (test accuracy, average of 3 seeds): **A 81.9%**, **B 38.0%**.

## Files

| File | What it does |
| --- | --- |
| `select_breeds.py` | copies the 10 breeds I use from `Images/` into `data/` |
| `make_split.py` | makes the fixed 70 / 15 / 15 train / val / test split (`splits.json`) |
| `common.py` | data loading, preprocessing, augmentation |
| `models.py` | the two models |
| `train.py` | trains and evaluates one model (`--method A` or `B`) |
| `run_experiments.py` | runs all 30 experiments (data size, augmentation, 3 seeds) |
| `analyze.py` | makes figures 1–4 and `figures/summary.md` |
| `confusion_analysis.py` | error analysis, figures 5–6 |
| `baseline.py` | simple baselines (majority class, logistic regression on pixels) |
| `test_sanity.py` | sanity-check tests |
| `app.py` | Gradio demo |
| `results/` | one JSON per training run (curves, test metrics, predictions) |
| `figures/` | all figures and summary tables |

## How to run

```bash
pip install -r requirements.txt

# 1. data (about 750 MB)
curl -LO https://vision.stanford.edu/aditya86/ImageNetDogs/images.tar && tar -xf images.tar
python select_breeds.py
python make_split.py

# 2. tests
python -m pytest -q test_sanity.py

# 3. train one model, or all experiments (about 1 hour on an M2 Pro laptop)
python train.py --method A
python run_experiments.py

# 4. figures, baselines, error analysis
python analyze.py
python baseline.py
python confusion_analysis.py

# 5. demo (needs the checkpoints from step 3)
python app.py
```

The model weights (`checkpoints/`) are not in the repo because they are large (188 MB);
`run_experiments.py` makes them again.
