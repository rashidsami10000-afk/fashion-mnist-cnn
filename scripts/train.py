"""Train the Fashion-MNIST CNN from the command line.

Example:
    python scripts/train.py --epochs 25
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fashion_cnn.config import ARTIFACTS_DIR, CLASSES, DATA_DIR, SEED
from fashion_cnn.data import (
    compute_norm,
    load_fashion_mnist,
    make_loaders,
    split_indices,
)
from fashion_cnn.model import FashionCNN
from fashion_cnn.train import fit


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    X_train, y_train, X_test, y_test = load_fashion_mnist(DATA_DIR)
    fit_idx, val_idx = split_indices(y_train, val_size=args.val_size, seed=args.seed)
    mean, std = compute_norm(X_train, fit_idx)

    train_loader, val_loader = make_loaders(
        X_train, y_train, fit_idx, val_idx, mean, std,
        batch_size=args.batch_size, seed=args.seed,
    )

    model = FashionCNN().to(device)
    result = fit(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        device=device,
        checkpoint_path=ARTIFACTS_DIR / "best_checkpoint.pt",
    )

    meta = {
        "model": "FashionCNN",
        "input_size": 28,
        "num_classes": 10,
        "classes": CLASSES,
        "normalize_mean": mean,
        "normalize_std": std,
        "val_accuracy": float(result["best_val"]),
        "best_epoch": int(result["best_epoch"]),
        "params": int(sum(p.numel() for p in model.parameters())),
        "seed": args.seed,
    }

    torch.save(model.state_dict(), ARTIFACTS_DIR / "fashion_cnn.pt")
    with open(ARTIFACTS_DIR / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nbest val accuracy: {result['best_val']:.4f}")
    print(f"saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
