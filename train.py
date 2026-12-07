"""Train and test one model.

Examples:
    python train.py --method A
    python train.py --method B --augment --train_frac 0.25 --seed 1

Saves results/<tag>.json (curves + test metrics) and checkpoints/<tag>.pt (best weights).
"""
import argparse, copy, json, os, time
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from common import DEVICE, get_loaders, set_seed
from models import MODELS, DEFAULT_EPOCHS, frozen_part, count_params


def run_epoch(model, loader, loss_fn, optimizer=None):
    """Train if an optimizer is given, else just evaluate. Returns loss, acc, preds, labels."""
    training = optimizer is not None
    model.train(training)
    if training and frozen_part(model) is not None:
        frozen_part(model).eval()   # keep the frozen BatchNorm stats from ImageNet

    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = loss_fn(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds += out.argmax(1).cpu().tolist()
            labels += y.cpu().tolist()
    return total_loss / len(labels), accuracy_score(labels, preds), preds, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(MODELS))
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="default: A 15, B 40")
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    if args.epochs is None:
        args.epochs = DEFAULT_EPOCHS[args.method]

    set_seed(args.seed)
    train_dl, val_dl, test_dl, classes = get_loaders(
        augment=args.augment, train_frac=args.train_frac, seed=args.seed)

    model = MODELS[args.method](len(classes)).to(DEVICE)
    total, trainable = count_params(model)
    print(f"Method {args.method}: {total:,} parameters, {trainable:,} trainable")
    print(f"{len(train_dl.dataset)} training images, augment={args.augment}, device {DEVICE}")

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    history, best_val, best_state, best_epoch = [], -1, None, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_dl, loss_fn, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_dl, loss_fn)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        mark = ""
        if va_acc > best_val:   # pick the best epoch by validation only
            best_val, best_epoch = va_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
            mark = " *"
        print(f"epoch {epoch:2d}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  |  "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}{mark}")
    train_time = time.time() - start

    # test once, with the best weights
    model.load_state_dict(best_state)
    _, te_acc, preds, labels = run_epoch(model, test_dl, loss_fn)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average=None, zero_division=0)
    cm = confusion_matrix(labels, preds)

    print(f"\nBest epoch: {best_epoch} (val acc {best_val:.3f}), training time {train_time:.0f}s")
    print(f"Test accuracy: {te_acc:.3f}   macro precision {prec.mean():.3f}  macro recall {rec.mean():.3f}")
    print("\nRecall per breed:")
    for c, r in sorted(zip(classes, rec), key=lambda t: t[1]):
        print(f"  {c:20s} {r:.2f}")

    tag = f"{args.method}_aug{int(args.augment)}_frac{args.train_frac}_seed{args.seed}"
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    with open(f"results/{tag}.json", "w") as f:
        json.dump(dict(args=vars(args), classes=classes, history=history,
                       best_epoch=best_epoch, best_val_acc=best_val, train_time_s=train_time,
                       n_train=len(train_dl.dataset), params_total=total, params_trainable=trainable,
                       test_acc=te_acc, test_precision=prec.tolist(), test_recall=rec.tolist(),
                       test_f1=f1.tolist(), confusion_matrix=cm.tolist(),
                       test_preds=preds, test_labels=labels), f, indent=1)
    torch.save(best_state, f"checkpoints/{tag}.pt")
    print(f"\nSaved results/{tag}.json")


if __name__ == "__main__":
    main()
