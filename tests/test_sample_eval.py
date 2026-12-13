import argparse
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("transformers")

import sample_eval  # noqa: E402
import train  # noqa: E402
from dataset import LatentCaptionDataset  # noqa: E402
from tests.conftest import TINY, randomize  # noqa: E402


class FakeVAE:
    """Mimics the AutoencoderKL decode interface: upsample 4->3 channels, 32 -> 256 px."""

    config = SimpleNamespace(scaling_factor=0.5)

    def decode(self, latents):
        img = torch.nn.functional.interpolate(latents[:, :3], scale_factor=8)
        return SimpleNamespace(sample=img)


def test_summarize_scores():
    stats = sample_eval.summarize_scores(torch.tensor([0.1, 0.3, 0.2, 0.4, 0.5]))
    assert stats == pytest.approx({"mean": 0.3, "median": 0.3, "min": 0.1, "max": 0.5})


def test_decode_latents_unscales_and_maps_to_unit_range():
    imgs = sample_eval.decode_latents(FakeVAE(), torch.full((1, 4, 32, 32), 0.25))
    assert imgs.shape == (1, 3, 256, 256)
    torch.testing.assert_close(imgs, torch.full_like(imgs, 0.75))  # (0.25/0.5 + 1) / 2
    assert sample_eval.decode_latents(FakeVAE(), torch.full((1, 4, 32, 32), 9.0)).max() == 1.0


def test_load_model_uses_ema_weights(tmp_path, tiny_model):
    model = tiny_model
    ema = randomize(type(model)(**TINY))
    opt = torch.optim.AdamW(model.parameters())
    sched = torch.optim.lr_scheduler.LambdaLR(opt, train.warmup_lambda(1))
    args = argparse.Namespace(**TINY)
    train.save_ckpt(str(tmp_path / "ckpt.pt"), model, ema, opt, sched, 1, args)

    loaded = sample_eval.load_model(str(tmp_path / "ckpt.pt"), "cpu")
    assert not loaded.training
    for k, v in ema.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], v)


def test_cfg_sweep_writes_one_grid_per_scale(tmp_path, cache_dir, random_tiny_model):
    val = LatentCaptionDataset(str(cache_dir / "val.pt"), caption_dropout=0.0)
    sample_eval.cfg_sweep(
        random_tiny_model, FakeVAE(), val, "cpu", str(tmp_path / "eval"), n_samples=2, num_steps=2, cfg_scales=(1, 3)
    )
    assert sorted(p.name for p in (tmp_path / "eval").iterdir()) == ["cfg_1.png", "cfg_3.png"]
