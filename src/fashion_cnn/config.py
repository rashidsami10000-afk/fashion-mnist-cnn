"""Shared configuration and constants."""

from pathlib import Path

SEED = 42

CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# src/fashion_cnn/config.py -> project root
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
ASSETS_DIR = ROOT / "assets"

for _d in (DATA_DIR, ARTIFACTS_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
