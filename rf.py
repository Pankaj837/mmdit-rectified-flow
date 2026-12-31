"""
Rectified Flow (Liu et al., "Flow Straight and Fast"; SD3/Flux use the same
velocity target in place of DDPM's epsilon-prediction, but SD3 draws t from a
logit-normal distribution instead of the uniform one used here).

Forward (noising) process: for real latent z_1 and noise z_0 ~ N(0,I),
    z_t = (1 - t) * z_0 + t * z_1,      t ~ U(0,1)
which is just a straight line between noise and data. The model predicts
the velocity along that line:
    v_target = z_1 - z_0
and the loss is plain MSE between predicted and target velocity — no
noise schedule, no beta tables, no SNR weighting to tune.

Sampling integrates the learned velocity field from t=0 (noise) to t=1
(data) with a simple Euler solver. The training paths are straight lines, but
the learned field is their average, so the sampling paths still bend.
"""

import torch


def rf_loss(model, z_1, text_seq, text_pooled, attn_mask, drop_mask=None):
    """One rectified-flow training step. Returns scalar MSE loss."""
    B = z_1.shape[0]
    z_0 = torch.randn_like(z_1)
    t = torch.rand(B, device=z_1.device, dtype=z_1.dtype)

    t_ = t.view(B, 1, 1, 1)
    z_t = (1 - t_) * z_0 + t_ * z_1
    v_target = z_1 - z_0

    v_pred = model(z_t, t, text_seq, text_pooled, attn_mask, drop_mask=drop_mask)
    return torch.mean((v_pred - v_target) ** 2)


@torch.no_grad()
def euler_sample(
    model,
    shape,
    text_seq,
    text_pooled,
    attn_mask,
    null_text_seq=None,
    null_text_pooled=None,
    null_attn_mask=None,
    num_steps=30,
    cfg_scale=5.0,
    device="cuda",
    generator=None,
):
    """
    Integrates dz/dt = v(z, t) from t=0 (pure noise) to t=1 (data) with a
    fixed-step Euler solver, applying classifier-free guidance at each step:
        v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond)
    cfg_scale=1.0 recovers plain conditional sampling (no guidance boost).
    """
    B = shape[0]
    z = torch.randn(shape, device=device, generator=generator)
    dt = 1.0 / num_steps

    use_cfg = cfg_scale != 1.0
    if use_cfg:
        assert null_text_seq is not None, "need null/negative conditioning for CFG"

    for i in range(num_steps):
        t = torch.full((B,), i * dt, device=device)

        if use_cfg:
            z_in = torch.cat([z, z], dim=0)
            t_in = torch.cat([t, t], dim=0)
            seq_in = torch.cat([text_seq, null_text_seq], dim=0)
            pooled_in = torch.cat([text_pooled, null_text_pooled], dim=0)
            mask_in = torch.cat([attn_mask, null_attn_mask], dim=0)
            v_out = model(z_in, t_in, seq_in, pooled_in, mask_in)
            v_cond, v_uncond = v_out.chunk(2, dim=0)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            v = model(z, t, text_seq, text_pooled, attn_mask)

        z = z + dt * v

    return z  # final z ≈ z_1 estimate, still in SD-VAE latent scale
