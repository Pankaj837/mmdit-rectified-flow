import pytest
import torch

pytest.importorskip("datasets")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from clip_baselines import floor_and_ceiling  # noqa: E402


def test_floor_and_ceiling():
    txt = torch.eye(3)
    val_img = torch.tensor([[1.0, 0, 0], [0, 0.6, 0.8], [0, 0, 1]])  # own caption: 1, 0.6, 1
    train_img = torch.tensor([[1.0, 0, 0], [0, 1, 0]])  # caption 0: 1 and 0; caption 1: 0 and 1; caption 2: 0 and 0
    r = floor_and_ceiling(val_img, train_img, txt, seen=torch.tensor([True, False, False]))
    expected = {
        "real image, all captions": 2.6 / 3,
        "real image, new captions": 0.8,
        "random training image, all captions": 1 / 3,
        "random training image, new captions": 0.25,
    }
    assert r.keys() == expected.keys()
    assert all(abs(r[k] - v) < 1e-5 for k, v in expected.items())
