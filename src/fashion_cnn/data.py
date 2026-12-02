"""Data loading, splitting, normalisation and the integrity audit."""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IDX_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/"
    "fashion-mnist/master/data/fashion/"
)


class ArrayDataset(Dataset):
    """Minimal Dataset over uint8 image arrays so the pipeline is loader-agnostic."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = self.images[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = np.frombuffer(f.read(16), dtype=">i4")
        if magic != 2051:
            raise ValueError(f"unexpected image magic number: {magic}")
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = np.frombuffer(f.read(8), dtype=">i4")
        if magic != 2049:
            raise ValueError(f"unexpected label magic number: {magic}")
        return np.frombuffer(f.read(), dtype=np.uint8)


def _download_idx(data_dir: Path):
    names = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz",
    }
    local = {}
    for key, name in names.items():
        dest = data_dir / name
        if not dest.exists():
            urllib.request.urlretrieve(IDX_URL + name, dest)
        local[key] = dest
    return (
        _read_idx_images(local["train_images"]),
        _read_idx_labels(local["train_labels"]),
        _read_idx_images(local["test_images"]),
        _read_idx_labels(local["test_labels"]),
    )


def load_fashion_mnist(data_dir: Path):
    """Return (X_train, y_train, X_test, y_test) as uint8 numpy arrays.

    Tries the torchvision mirror first and falls back to the raw IDX files.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        from torchvision import datasets

        train = datasets.FashionMNIST(data_dir, train=True, download=True)
        test = datasets.FashionMNIST(data_dir, train=False, download=True)
        return (
            train.data.numpy(),
            train.targets.numpy(),
            test.data.numpy(),
            test.targets.numpy(),
        )
    except Exception:
        return _download_idx(data_dir)


def split_indices(labels: np.ndarray, val_size: int = 5000, seed: int = 42):
    """Stratified train/validation index split over the training labels."""
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(labels))
    fit_idx, val_idx = train_test_split(
        indices, test_size=val_size, stratify=labels, random_state=seed
    )
    return fit_idx, val_idx


def compute_norm(images: np.ndarray, indices: np.ndarray) -> tuple[float, float]:
    """Mean/std computed from the fitting split only (never from val or test)."""
    subset = images[indices].astype(np.float32) / 255.0
    return float(subset.mean()), float(subset.std())


def make_transforms(mean: float, std: float):
    """Return (train_transform, eval_transform)."""
    train_tf = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((mean,), (std,)),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize((mean,), (std,)),
        ]
    )
    return train_tf, eval_tf


def make_loaders(
    X: np.ndarray,
    y: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    mean: float,
    std: float,
    batch_size: int = 128,
    seed: int = 42,
):
    """Build fit/val loaders. The test loader is built separately on purpose."""
    train_tf, eval_tf = make_transforms(mean, std)
    generator = torch.Generator().manual_seed(seed)
    fit_loader = DataLoader(
        ArrayDataset(X[fit_idx], y[fit_idx], train_tf),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        ArrayDataset(X[val_idx], y[val_idx], eval_tf),
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )
    return fit_loader, val_loader


def make_test_loader(
    X_test: np.ndarray,
    y_test: np.ndarray,
    mean: float,
    std: float,
    batch_size: int = 256,
):
    _, eval_tf = make_transforms(mean, std)
    return DataLoader(
        ArrayDataset(X_test, y_test, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


def audit_dataset(X_train, y_train, X_test, y_test) -> dict:
    """Hash-based integrity audit: duplicates, leakage, blanks and label range."""

    def hashes(images):
        return [hashlib.md5(img.tobytes()).hexdigest() for img in images]

    h_train, h_test = hashes(X_train), hashes(X_test)
    stds = X_train.reshape(len(X_train), -1).std(axis=1)
    return {
        "duplicate images in train": len(h_train) - len(set(h_train)),
        "duplicate images in test": len(h_test) - len(set(h_test)),
        "train/test identical images": len(set(h_train) & set(h_test)),
        "constant (blank) images": int((stds < 1e-6).sum()),
        "invalid labels": int(
            ((y_train < 0) | (y_train > 9)).sum() + ((y_test < 0) | (y_test > 9)).sum()
        ),
    }
