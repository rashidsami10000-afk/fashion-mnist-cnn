import torch

from fashion_cnn.model import FashionCNN


def test_forward_output_shape():
    model = FashionCNN()
    out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)


def test_parameter_count():
    assert sum(p.numel() for p in FashionCNN().parameters()) == 390890


def test_save_load_roundtrip(tmp_path):
    model = FashionCNN()
    model.eval()
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)

    clone = FashionCNN()
    clone.load_state_dict(torch.load(path))
    clone.eval()

    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        assert torch.allclose(model(x), clone(x), atol=1e-6)
