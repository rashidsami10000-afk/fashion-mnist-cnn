import numpy as np

from fashion_cnn.config import DATA_DIR, SEED
from fashion_cnn.data import (
    audit_dataset,
    compute_norm,
    load_fashion_mnist,
    make_transforms,
    split_indices,
)


def test_dataset_shapes():
    X_train, y_train, X_test, y_test = load_fashion_mnist(DATA_DIR)
    assert X_train.shape == (60000, 28, 28)
    assert X_test.shape == (10000, 28, 28)
    assert y_train.shape == (60000,)
    assert y_test.shape == (10000,)
    assert X_train.dtype == np.uint8


def test_split_is_disjoint_and_stratified():
    _, y_train, _, _ = load_fashion_mnist(DATA_DIR)
    fit_idx, val_idx = split_indices(y_train, val_size=5000, seed=SEED)

    assert len(fit_idx) == 55000
    assert len(val_idx) == 5000
    assert len(np.intersect1d(fit_idx, val_idx)) == 0

    counts = np.bincount(y_train[val_idx], minlength=10)
    assert counts.min() >= 480 and counts.max() <= 520


def test_normalisation_stats_are_finite():
    X_train, y_train, _, _ = load_fashion_mnist(DATA_DIR)
    fit_idx, _ = split_indices(y_train, seed=SEED)
    mean, std = compute_norm(X_train, fit_idx)
    assert 0.0 < mean < 1.0
    assert 0.1 < std < 1.0


def test_transforms_produce_expected_tensor():
    train_tf, eval_tf = make_transforms(0.286, 0.353)
    image = np.zeros((28, 28), dtype=np.uint8)
    assert train_tf(image).shape == (1, 28, 28)
    assert eval_tf(image).shape == (1, 28, 28)


def test_audit_flags_nothing_on_clean_synthetic_data():
    rng = np.random.default_rng(0)
    X_train = rng.integers(0, 255, size=(20, 28, 28), dtype=np.uint8)
    X_test = rng.integers(0, 255, size=(10, 28, 28), dtype=np.uint8)
    y_train = rng.integers(0, 10, size=20)
    y_test = rng.integers(0, 10, size=10)

    report = audit_dataset(X_train, y_train, X_test, y_test)
    assert report["duplicate images in train"] == 0
    assert report["train/test identical images"] == 0
    assert report["invalid labels"] == 0
