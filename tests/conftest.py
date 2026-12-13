"""Shared fixtures: tiny MMDiT configs and fake data_cache.py shards (no downloads)."""

import pytest
import torch
import torch.nn as nn

from model import MMDiT

TINY = {"hidden_size": 32, "depth": 2, "num_heads": 2}
N_TXT, TXT_DIM = 77, 768


def randomize(model, std=0.05):
    """Overwrite every parameter with noise so zero-initialised (AdaLN-Zero) paths are active."""
    gen = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * std)
    return model


def make_batch(batch_size=2, n_real_tokens=10, seed=0):
    """Random (latents, t, text_seq, text_pooled, attn_mask) with right-padded captions."""
    gen = torch.Generator().manual_seed(seed)
    latents = torch.randn(batch_size, 4, 32, 32, generator=gen)
    t = torch.rand(batch_size, generator=gen)
    text_seq = torch.randn(batch_size, N_TXT, TXT_DIM, generator=gen)
    text_pooled = torch.randn(batch_size, TXT_DIM, generator=gen)
    attn_mask = torch.zeros(batch_size, N_TXT, dtype=torch.long)
    attn_mask[:, :n_real_tokens] = 1
    return latents, t, text_seq, text_pooled, attn_mask


def write_fake_cache(path, n=8, seed=0):
    """Write a shard with the exact keys/shapes data_cache.py produces."""
    gen = torch.Generator().manual_seed(seed)
    attn_mask = torch.zeros(n, N_TXT, dtype=torch.long)
    attn_mask[:, :12] = 1
    torch.save(
        {
            "latents": torch.randn(n, 4, 32, 32, generator=gen),
            "text_seq": torch.randn(n, N_TXT, TXT_DIM, generator=gen),
            "text_pooled": torch.randn(n, TXT_DIM, generator=gen),
            "attn_mask": attn_mask,
            "captions": [f"caption {i}" for i in range(n)],
        },
        path,
    )
    return path


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return MMDiT(**TINY).eval()


@pytest.fixture
def random_tiny_model(tiny_model):
    return randomize(tiny_model)


@pytest.fixture
def cache_dir(tmp_path):
    write_fake_cache(tmp_path / "train.pt", n=8, seed=0)
    write_fake_cache(tmp_path / "val.pt", n=5, seed=1)
    return tmp_path


class ConstantVelocity(nn.Module):
    """Stand-in model whose velocity is the first entry of the pooled text embedding, everywhere."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, z, t, text_seq, text_pooled, attn_mask, drop_mask=None):
        self.calls.append({"batch": z.shape[0], "t": t.clone()})
        return text_pooled[:, :1].view(-1, 1, 1, 1).expand_as(z).clone()
