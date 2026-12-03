"""Training loop with early stopping and best-checkpoint restore."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn


def train_one_epoch(model, loader, criterion, optimizer, device="cpu"):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(xb)
        correct += (logits.argmax(1) == yb).sum().item()
        seen += len(xb)
    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader, criterion, device="cpu"):
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * len(xb)
        correct += (logits.argmax(1) == yb).sum().item()
        seen += len(xb)
    return total_loss / seen, correct / seen


def fit(
    model,
    train_loader,
    val_loader,
    epochs: int = 25,
    patience: int = 6,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.1,
    device="cpu",
    checkpoint_path: str | Path | None = None,
    verbose: bool = True,
):
    """Train with AdamW + cosine annealing, keep the best validation checkpoint.

    Returns a dict with the history and the best epoch/accuracy.
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }
    best_val, best_epoch, bad_epochs = 0.0, 0, 0
    started = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        lr_now = scheduler.get_last_lr()[0]
        scheduler.step()

        for key, value in (
            ("epoch", epoch),
            ("train_loss", tr_loss),
            ("train_acc", tr_acc),
            ("val_loss", va_loss),
            ("val_acc", va_acc),
            ("lr", lr_now),
        ):
            history[key].append(value)

        marker = ""
        if va_acc > best_val:
            best_val, best_epoch, bad_epochs = va_acc, epoch, 0
            if checkpoint_path is not None:
                torch.save(model.state_dict(), checkpoint_path)
            marker = "  <- best"
        else:
            bad_epochs += 1

        if verbose:
            print(
                f"epoch {epoch:02d}/{epochs}  train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}  "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}  lr={lr_now:.2e}{marker}"
            )

        if bad_epochs >= patience:
            if verbose:
                print(f"early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    return {
        "history": history,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "epochs_run": len(history["epoch"]),
        "train_time_s": time.time() - started,
    }
