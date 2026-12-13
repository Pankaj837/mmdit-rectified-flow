import pytest
import torch
import torch.nn as nn

from rf import euler_sample, rf_loss
from tests.conftest import ConstantVelocity


class Recorder(nn.Module):
    def forward(self, z_t, t, text_seq, text_pooled, attn_mask, drop_mask=None):
        self.z_t, self.t, self.drop_mask = z_t, t, drop_mask
        return torch.zeros_like(z_t)


def test_rf_loss_uses_straight_line_interpolation_and_velocity_target():
    z_1 = torch.randn(3, 4, 8, 8)
    model = Recorder()
    drop = torch.tensor([True, False, False])

    torch.manual_seed(7)
    loss = rf_loss(model, z_1, None, None, None, drop_mask=drop)

    torch.manual_seed(7)  # replay rf_loss's draws: noise first, then t
    z_0 = torch.randn_like(z_1)
    t = torch.rand(3)
    torch.testing.assert_close(model.t, t)
    torch.testing.assert_close(model.z_t, (1 - t.view(3, 1, 1, 1)) * z_0 + t.view(3, 1, 1, 1) * z_1)
    torch.testing.assert_close(loss, torch.mean((z_1 - z_0) ** 2))
    assert model.drop_mask is drop


def test_rf_loss_backprops(random_tiny_model):
    from tests.conftest import make_batch

    latents, _, seq, pooled, mask = make_batch()
    loss = rf_loss(random_tiny_model, latents, seq, pooled, mask)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert random_tiny_model.final_layer.linear.weight.grad is not None


def _cond(batch, value):
    pooled = torch.zeros(batch, 768)
    pooled[:, 0] = value
    return torch.zeros(batch, 77, 768), pooled, torch.ones(batch, 77)


def test_euler_is_exact_for_constant_velocity():
    model = ConstantVelocity()
    seq, pooled, mask = _cond(2, 0.5)
    z = euler_sample(
        model,
        (2, 4, 8, 8),
        seq,
        pooled,
        mask,
        num_steps=7,
        cfg_scale=1.0,
        device="cpu",
        generator=torch.Generator().manual_seed(0),
    )
    z_0 = torch.randn((2, 4, 8, 8), generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(z, z_0 + 0.5)
    # No guidance -> one forward per step, timesteps i/N for i = 0..N-1.
    assert [c["batch"] for c in model.calls] == [2] * 7
    torch.testing.assert_close(torch.stack([c["t"][0] for c in model.calls]), torch.arange(7) / 7)


@pytest.mark.parametrize("w", [0.0, 3.0, 7.5])
def test_euler_cfg_combines_cond_and_uncond(w):
    model = ConstantVelocity()
    seq, pooled, mask = _cond(2, 1.0)
    null_seq, null_pooled, null_mask = _cond(2, -0.25)
    z = euler_sample(
        model,
        (2, 4, 8, 8),
        seq,
        pooled,
        mask,
        null_seq,
        null_pooled,
        null_mask,
        num_steps=4,
        cfg_scale=w,
        device="cpu",
        generator=torch.Generator().manual_seed(1),
    )
    z_0 = torch.randn((2, 4, 8, 8), generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(z, z_0 + (-0.25 + w * (1.0 - -0.25)))
    assert all(c["batch"] == 4 for c in model.calls)  # cond + uncond batched together


def test_euler_cfg_requires_null_conditioning():
    seq, pooled, mask = _cond(1, 1.0)
    with pytest.raises(AssertionError):
        euler_sample(ConstantVelocity(), (1, 4, 8, 8), seq, pooled, mask, cfg_scale=5.0, device="cpu")


def test_euler_sampling_is_reproducible_with_generator(random_tiny_model):
    m = random_tiny_model
    seq, pooled, mask = _cond(2, 1.0)
    null = (m.null_text_seq.expand(2, -1, -1), m.null_text_pooled.expand(2, -1), torch.ones(2, 77))
    kw = {"num_steps": 3, "cfg_scale": 5.0, "device": "cpu"}
    a = euler_sample(m, (2, 4, 32, 32), seq, pooled, mask, *null, generator=torch.Generator().manual_seed(3), **kw)
    b = euler_sample(m, (2, 4, 32, 32), seq, pooled, mask, *null, generator=torch.Generator().manual_seed(3), **kw)
    torch.testing.assert_close(a, b)
