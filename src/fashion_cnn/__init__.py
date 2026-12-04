"""Fashion-MNIST classification pipeline."""

from .config import CLASSES, SEED
from .data import (
    ArrayDataset,
    audit_dataset,
    compute_norm,
    load_fashion_mnist,
    make_loaders,
    make_test_loader,
    make_transforms,
    split_indices,
)
from .evaluate import predict, predict_tta, top_confusions
from .inference import load_model, predict_image
from .model import FashionCNN
from .train import evaluate, fit, train_one_epoch

__all__ = [
    "CLASSES",
    "SEED",
    "ArrayDataset",
    "audit_dataset",
    "compute_norm",
    "load_fashion_mnist",
    "make_loaders",
    "make_test_loader",
    "make_transforms",
    "split_indices",
    "predict",
    "predict_tta",
    "top_confusions",
    "load_model",
    "predict_image",
    "FashionCNN",
    "evaluate",
    "fit",
    "train_one_epoch",
]
