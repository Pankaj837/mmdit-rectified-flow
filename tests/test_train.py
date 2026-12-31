import pytest
import torch
import torch.nn as nn

import train
from tests.conftest import TINY


def _cli(cache_dir, out_dir, steps, *extra):
    return [
        "--cache_dir",
        str(cache_dir),
        "--out_dir",
        str(out_dir),
        "--steps",
        str(steps),
        "--hidden_size",
        str(TINY["hidden_size"]),
        "--depth",
        "1",
        "--num_heads",
        str(TINY["num_heads"]),
        "--batch_size",
        "4",
        "--num_workers",
        "0",
        "--warmup_steps",
        "10",
        "--lr",
        "1e-3",
        "--ckpt_every",
        "2",
        "--no_wandb",
        *extra,
    ]


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_update_ema():
    ema, model = nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)
    nn.init.zeros_(ema.weight)
    nn.init.ones_(model.weight)
    train.update_ema(ema, model, decay=0.9)
    torch.testing.assert_close(ema.weight, torch.full((2, 2), 0.1))


def test_warmup_lambda():
    f = train.warmup_lambda(4)
    assert [f(s) for s in range(6)] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.0]
    assert train.warmup_lambda(0)(0) == 1.0


def test_resume_continues_step_count_and_learning_rate(cache_dir, tmp_path):
    out = tmp_path / "run"
    train.main(_cli(cache_dir, out, 3))
    ckpt = _load(out / "ckpt.pt")
    assert ckpt["step"] == 3
    assert ckpt["scheduler"]["last_epoch"] == 3
    assert ckpt["args"]["seed"] == 0

    train.main(_cli(cache_dir, out, 5, "--resume", str(out / "ckpt.pt")))
    ckpt = _load(out / "ckpt.pt")
    assert ckpt["step"] == 5
    # LR continues the warmup (5/10 of base) instead of restarting it.
    assert ckpt["optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-3 * 5 / 10)


def test_resume_does_not_replay_the_first_session(cache_dir, tmp_path, monkeypatch):
    seen, rf_loss = [], train.rf_loss

    def spy(model, latents, *rest):
        seen.append(latents.flatten(1).sum(1).tolist())  # which samples, in which order
        return rf_loss(model, latents, *rest)

    monkeypatch.setattr(train, "rf_loss", spy)
    out = tmp_path / "run"
    train.main(_cli(cache_dir, out, 2))
    train.main(_cli(cache_dir, out, 4, "--resume", str(out / "ckpt.pt")))
    assert len(seen) == 4 and seen[:2] != seen[2:]


def test_resume_from_checkpoint_without_scheduler_state(cache_dir, tmp_path):
    out = tmp_path / "run"
    train.main(_cli(cache_dir, out, 6))
    legacy = _load(out / "ckpt.pt")
    del legacy["scheduler"]  # checkpoints written before the scheduler was saved
    torch.save(legacy, out / "legacy.pt")

    train.main(_cli(cache_dir, out, 7, "--resume", str(out / "legacy.pt")))
    assert _load(out / "ckpt.pt")["optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-3 * 7 / 10)


def test_missing_resume_path_starts_fresh(cache_dir, tmp_path, capsys):
    out = tmp_path / "run"
    train.main(_cli(cache_dir, out, 1, "--resume", str(out / "ckpt.pt")))
    assert "starting from scratch" in capsys.readouterr().out
    assert _load(out / "ckpt.pt")["step"] == 1


def test_training_is_seeded(cache_dir, tmp_path):
    train.main(_cli(cache_dir, tmp_path / "a", 2))
    train.main(_cli(cache_dir, tmp_path / "b", 2))
    a, b = _load(tmp_path / "a" / "ckpt.pt"), _load(tmp_path / "b" / "ckpt.pt")
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k])


def test_quick_sample_grid(random_tiny_model, cache_dir):
    from dataset import LatentCaptionDataset

    ds = LatentCaptionDataset(str(cache_dir / "train.pt"), caption_dropout=0.0)
    grid = train.quick_sample_grid(random_tiny_model, ds, "cpu", n=2, num_steps=2)
    assert grid.shape[0] == 3 and torch.isfinite(grid).all()


def test_ema_decay_warmup():
    assert train.ema_decay_at(0, 0.9999, warmup=False) == 0.9999
    assert train.ema_decay_at(0, 0.9999, warmup=True) == 0.1
    assert train.ema_decay_at(10**7, 0.9999, warmup=True) == 0.9999
