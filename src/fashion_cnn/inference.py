"""Load a saved model and run inference on a single image."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .model import FashionCNN


def load_model(artifacts_dir: str | Path, device="cpu"):
    """Rebuild the network from disk and return (model, metadata)."""
    artifacts_dir = Path(artifacts_dir)
    with open(artifacts_dir / "model_meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    model = FashionCNN(n_classes=meta["num_classes"])
    state = torch.load(artifacts_dir / "fashion_cnn.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, meta


def build_transform(meta: dict):
    return transforms.Compose(
        [
            transforms.Grayscale(),
            transforms.Resize((meta["input_size"], meta["input_size"])),
            transforms.ToTensor(),
            transforms.Normalize((meta["normalize_mean"],), (meta["normalize_std"],)),
        ]
    )


@torch.no_grad()
def predict_image(model, image, meta: dict, device="cpu"):
    """Predict a single PIL image or HxW uint8 array.

    Returns (class_name, confidence, full_probability_vector).
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    tensor = build_transform(meta)(image).unsqueeze(0).to(device)
    probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())
    return meta["classes"][idx], float(probs[idx]), probs
