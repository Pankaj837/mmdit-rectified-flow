import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from diagnose_conditioning import conditioning_gap  # noqa: E402


def _batch(b=3):
    g = torch.Generator().manual_seed(1)
    return (
        torch.randn(b, 4, 32, 32, generator=g),
        torch.randn(b, 77, 768, generator=g),
        torch.randn(b, 768, generator=g),
        torch.ones(b, 77),
    )


class TextBlind(torch.nn.Module):
    """Predicts a velocity that ignores the caption entirely."""

    def forward(self, z_t, t, text_seq, text_pooled, attn_mask, drop_mask=None):
        return z_t * 2 + t.view(-1, 1, 1, 1)


class TextOnly(torch.nn.Module):
    """Predicts velocity 1 with the caption and 0 with the null caption."""

    def forward(self, z_t, t, text_seq, text_pooled, attn_mask, drop_mask=None):
        v = torch.ones_like(z_t)
        return v if drop_mask is None else torch.where(drop_mask.view(-1, 1, 1, 1), 0 * v, v)


def test_model_that_ignores_text_has_zero_gap():
    r = conditioning_gap(TextBlind(), *_batch(), t=0.5)
    assert r["diff_norm"] == 0.0 and r["ratio"] == 0.0


def test_model_driven_only_by_text_has_full_gap():
    r = conditioning_gap(TextOnly(), *_batch(), t=0.9)
    assert abs(r["ratio"] - 1.0) < 1e-6
    assert abs(r["cond_norm"] - (4 * 32 * 32) ** 0.5) < 1e-3


def test_real_model_runs_and_is_seeded(random_tiny_model):
    a = conditioning_gap(random_tiny_model, *_batch(), t=0.1, seed=0)
    b = conditioning_gap(random_tiny_model, *_batch(), t=0.1, seed=0)
    assert a == b and a["ratio"] >= 0
