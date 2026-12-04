import json

import numpy as np
import torch

from fashion_cnn.config import CLASSES
from fashion_cnn.inference import load_model, predict_image
from fashion_cnn.model import FashionCNN


def _make_artifacts(tmp_path):
    model = FashionCNN()
    torch.save(model.state_dict(), tmp_path / "fashion_cnn.pt")
    meta = {
        "model": "FashionCNN",
        "input_size": 28,
        "num_classes": 10,
        "classes": CLASSES,
        "normalize_mean": 0.2862,
        "normalize_std": 0.3531,
    }
    (tmp_path / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def test_load_model_returns_eval_mode(tmp_path):
    _make_artifacts(tmp_path)
    model, meta = load_model(tmp_path)
    assert not model.training
    assert meta["num_classes"] == 10


def test_predict_image_on_array(tmp_path):
    _make_artifacts(tmp_path)
    model, meta = load_model(tmp_path)

    image = np.random.default_rng(0).integers(0, 255, (28, 28), dtype=np.uint8)
    label, confidence, probs = predict_image(model, image, meta)

    assert label in CLASSES
    assert 0.0 <= confidence <= 1.0
    assert probs.shape == (10,)
    assert abs(float(probs.sum()) - 1.0) < 1e-4
