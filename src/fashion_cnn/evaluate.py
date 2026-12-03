"""Prediction helpers, including flip test-time augmentation."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def predict(model, loader, device="cpu"):
    """Return (predicted labels, class probabilities) for a loader."""
    model.eval()
    preds, probs = [], []
    for xb, _ in loader:
        logits = model(xb.to(device))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


@torch.no_grad()
def predict_tta(model, loader, device="cpu"):
    """Average softmax over the image and its horizontal mirror."""
    model.eval()
    probs = []
    for xb, _ in loader:
        xb = xb.to(device)
        p = torch.softmax(model(xb), 1)
        p = p + torch.softmax(model(torch.flip(xb, dims=[3])), 1)
        probs.append((p / 2).cpu().numpy())
    probs = np.concatenate(probs)
    return probs.argmax(1), probs


def top_confusions(cm, class_names, limit: int = 10):
    """Rank off-diagonal confusion-matrix cells as (count, true, predicted)."""
    pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), class_names[i], class_names[j]))
    pairs.sort(reverse=True)
    return pairs[:limit]
