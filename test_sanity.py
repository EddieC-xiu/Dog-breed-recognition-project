"""Sanity checks for the data split, the models and the training loop.

Run:  ~/anaconda3/bin/python -m pytest -q test_sanity.py
"""
import math
from collections import Counter
import torch
import torch.nn as nn

from common import load_splits, subsample, DogDataset, plain_tf, DEVICE
from models import make_transfer_model, make_scratch_cnn, frozen_part, count_params
from train import run_epoch

S = load_splits()


# ---------- data ----------
def test_split_sizes_and_no_overlap():
    tr, va, te = ({p for p, _ in S[k]} for k in ("train", "val", "test"))
    assert (len(tr), len(va), len(te)) == (1258, 270, 270)
    assert not (tr & va) and not (tr & te) and not (va & te)   # no image in two splits


def test_split_is_stratified():
    # every breed should have about 70% / 15% / 15% of its images in train / val / test
    total = Counter(y for k in ("train", "val", "test") for _, y in S[k])
    for k, share in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        c = Counter(y for _, y in S[k])
        for y in total:
            assert abs(c[y] / total[y] - share) < 0.02


def test_subsample_keeps_breed_balance():
    sub = subsample(S["train"], 0.1, seed=0)
    assert len(sub) == 126
    full, small = Counter(y for _, y in S["train"]), Counter(y for _, y in sub)
    for y in full:
        assert abs(small[y] - 0.1 * full[y]) <= 1


def test_image_tensor_shape_and_range():
    x, y = DogDataset(S["test"][:1], plain_tf)[0]
    assert x.shape == (3, 224, 224)
    assert -3 < x.min() and x.max() < 3          # normalized, not raw 0-255 pixels


# ---------- models ----------
def test_transfer_model_only_trains_the_head():
    m = make_transfer_model(10)
    total, trainable = count_params(m)
    assert trainable == 1280 * 10 + 10           # weights + biases of the new layer
    assert all(not p.requires_grad for p in m.features.parameters())


def test_scratch_model_output_shape_and_params():
    m = make_scratch_cnn(10)
    assert m(torch.randn(2, 3, 224, 224)).shape == (2, 10)
    assert count_params(m) == (981802, 981802)


def test_frozen_batchnorm_stats_do_not_change():
    # during training the frozen BatchNorm layers must stay in eval mode
    m = make_transfer_model(10).to(DEVICE)
    before = [b.running_mean.clone() for b in m.features.modules() if isinstance(b, nn.BatchNorm2d)]
    loader = torch.utils.data.DataLoader(DogDataset(S["train"][:16], plain_tf), batch_size=8)
    run_epoch(m, loader, nn.CrossEntropyLoss(), torch.optim.Adam(m.classifier.parameters()))
    after = [b.running_mean for b in m.features.modules() if isinstance(b, nn.BatchNorm2d)]
    assert all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(before, after))


def test_initial_loss_is_about_log10():
    # a random 10-class model should start near loss = ln(10) = 2.30
    torch.manual_seed(0)
    m = make_scratch_cnn(10).eval()
    x, y = next(iter(torch.utils.data.DataLoader(DogDataset(S["train"][:32], plain_tf), batch_size=32)))
    loss = nn.CrossEntropyLoss()(m(x), y).item()
    assert abs(loss - math.log(10)) < 0.5


def test_scratch_model_can_overfit_a_tiny_batch():
    # if the model and the training step are wired correctly, it should memorize 16 images
    torch.manual_seed(0)
    m = make_scratch_cnn(10).to(DEVICE)
    x, y = next(iter(torch.utils.data.DataLoader(DogDataset(S["train"][:16], plain_tf), batch_size=16)))
    x, y = x.to(DEVICE), y.to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(100):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(m(x), y)
        loss.backward()
        opt.step()
    m.eval()
    assert (m(x).argmax(1) == y).float().mean().item() == 1.0
