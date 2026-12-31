"""
MMDiT-lite: a from-scratch, minimal re-implementation of SD3's MMDiT block
(structurally referencing cloneofsimo/minRF, rewritten so every line is
mine to explain). The core idea that distinguishes this from a plain
DiT-with-cross-attention:

    Image tokens and text tokens each have their OWN QKV/MLP/AdaLN weights
    (two full transformer streams), but at every block the two streams are
    concatenated and go through a SINGLE joint self-attention op, then are
    split back apart before their separate MLPs. This lets text tokens
    update their own representation too (unlike cross-attention, where the
    text side is frozen/read-only), which is what SD3's paper found gives
    better prompt adherence.

Conditioning: timestep embedding + pooled CLIP text embedding are summed
into one vector `c`, which drives AdaLN-Zero modulation in both streams
(so the velocity output is conditioned on the caption + noise level).
SD3 does the same with more text encoders; see "Differences from SD3" in
the README.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x, shift, scale):
    """AdaLN modulation: per-sample shift/scale (B, D) broadcast over tokens of x (B, N, D)."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding -> 2-layer MLP, as in DiT/ADM."""

    def __init__(self, hidden_size, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device).float() / half)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t):
        # t in [0, 1] (rectified flow convention) -> scale up for a useful
        # sinusoidal spread, matching common RF implementations.
        t_freq = self.timestep_embedding(t * 1000.0, self.freq_dim)
        return self.mlp(t_freq)


def get_2d_sincos_pos_embed(hidden_size, grid_size):
    """Fixed (non-learned) 2D sin-cos positional embedding, DiT-style."""
    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    grid = torch.meshgrid(grid_w, grid_h, indexing="ij")
    grid = torch.stack(grid, dim=0).reshape(2, 1, grid_size, grid_size)

    def embed_1d(dim, pos):
        omega = torch.arange(dim // 2, dtype=torch.float32) / (dim / 2.0)
        omega = 1.0 / (10000**omega)
        pos = pos.reshape(-1)
        out = pos[:, None] * omega[None, :]
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    emb_h = embed_1d(hidden_size // 2, grid[0])
    emb_w = embed_1d(hidden_size // 2, grid[1])
    return torch.cat([emb_h, emb_w], dim=1)  # (grid_size*grid_size, hidden_size)


class PatchEmbed(nn.Module):
    """Non-overlapping p x p patches -> tokens, plus fixed 2D sin-cos positions."""

    def __init__(self, in_channels, patch_size, hidden_size, grid_size):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)
        pos = get_2d_sincos_pos_embed(hidden_size, grid_size)
        self.register_buffer("pos_embed", pos.unsqueeze(0), persistent=False)  # (1,N,hidden)

    def forward(self, x):
        x = self.proj(x)  # (B, hidden, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)  # (B, N, hidden)
        return x + self.pos_embed


class Mlp(nn.Module):
    """Transformer feed-forward: Linear -> GELU(tanh) -> Linear."""

    def __init__(self, hidden_size, mlp_ratio=4.0):
        super().__init__()
        inner = int(hidden_size * mlp_ratio)
        self.fc1 = nn.Linear(hidden_size, inner)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(inner, hidden_size)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class MMDiTBlock(nn.Module):
    """One dual-stream MMDiT block: separate weights per modality, joint attention."""

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.norm1_img = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm1_txt = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.qkv_img = nn.Linear(hidden_size, hidden_size * 3)
        self.qkv_txt = nn.Linear(hidden_size, hidden_size * 3)
        self.proj_img = nn.Linear(hidden_size, hidden_size)
        self.proj_txt = nn.Linear(hidden_size, hidden_size)

        self.norm2_img = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm2_txt = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp_img = Mlp(hidden_size, mlp_ratio)
        self.mlp_txt = Mlp(hidden_size, mlp_ratio)

        # AdaLN-Zero: predict 6 modulation params (shift/scale/gate x2) per stream.
        # Zero-init the final linear so each block starts as an identity op —
        # standard DiT trick, makes deep RF/diffusion transformers trainable.
        self.adaLN_img = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        self.adaLN_txt = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        nn.init.zeros_(self.adaLN_img[-1].weight)
        nn.init.zeros_(self.adaLN_img[-1].bias)
        nn.init.zeros_(self.adaLN_txt[-1].weight)
        nn.init.zeros_(self.adaLN_txt[-1].bias)

    def _qkv(self, x, linear, B, N):
        qkv = linear(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        return qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)

    def forward(self, img, txt, c, key_padding_mask=None):
        B, N_img, _ = img.shape
        _, N_txt, _ = txt.shape

        s1i, sc1i, g1i, s2i, sc2i, g2i = self.adaLN_img(c).chunk(6, dim=-1)
        s1t, sc1t, g1t, s2t, sc2t, g2t = self.adaLN_txt(c).chunk(6, dim=-1)

        img_mod = modulate(self.norm1_img(img), s1i, sc1i)
        txt_mod = modulate(self.norm1_txt(txt), s1t, sc1t)

        q_i, k_i, v_i = self._qkv(img_mod, self.qkv_img, B, N_img)
        q_t, k_t, v_t = self._qkv(txt_mod, self.qkv_txt, B, N_txt)

        q = torch.cat([q_i, q_t], dim=2)  # (B, heads, N_img+N_txt, head_dim)
        k = torch.cat([k_i, k_t], dim=2)
        v = torch.cat([v_i, v_t], dim=2)

        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, N_img+N_txt) bool, True = keep
            attn_mask = key_padding_mask[:, None, None, :]  # broadcast over heads/queries
            attn_mask = torch.zeros_like(attn_mask, dtype=q.dtype).masked_fill(~attn_mask, float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # (B,heads,N,head_dim)
        out = out.transpose(1, 2).reshape(B, N_img + N_txt, -1)
        img_attn, txt_attn = out[:, :N_img], out[:, N_img:]

        img = img + g1i.unsqueeze(1) * self.proj_img(img_attn)
        txt = txt + g1t.unsqueeze(1) * self.proj_txt(txt_attn)

        img = img + g2i.unsqueeze(1) * self.mlp_img(modulate(self.norm2_img(img), s2i, sc2i))
        txt = txt + g2t.unsqueeze(1) * self.mlp_txt(modulate(self.norm2_txt(txt), s2t, sc2t))
        return img, txt


class FinalLayer(nn.Module):
    """AdaLN-Zero final projection back to patch-pixel space, image stream only."""

    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, img, c):
        shift, scale = self.adaLN(c).chunk(2, dim=-1)
        img = modulate(self.norm(img), shift, scale)
        return self.linear(img)


class MMDiT(nn.Module):
    """Latent MMDiT: patchified image stream + CLIP text stream, joint attention, velocity output."""

    def __init__(
        self,
        in_channels=4,
        latent_size=32,
        patch_size=2,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        text_dim=768,
        max_text_tokens=77,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.grid_size = latent_size // patch_size
        self.out_channels = in_channels

        self.patch_embed = PatchEmbed(in_channels, patch_size, hidden_size, self.grid_size)
        self.text_proj = nn.Linear(text_dim, hidden_size)
        self.pooled_proj = nn.Linear(text_dim, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.text_pos_embed = nn.Parameter(torch.zeros(1, max_text_tokens, hidden_size))
        nn.init.normal_(self.text_pos_embed, std=0.02)

        # Learned null conditioning for classifier-free guidance dropout,
        # applied in raw CLIP space before projection.
        self.null_text_seq = nn.Parameter(torch.zeros(1, max_text_tokens, text_dim))
        self.null_text_pooled = nn.Parameter(torch.zeros(1, text_dim))

        self.blocks = nn.ModuleList([MMDiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

    def unpatchify(self, x):
        """(B, N_img, p*p*C) patch tokens -> (B, C, H, W) latent."""
        B, N, _ = x.shape
        p, g, c = self.patch_size, self.grid_size, self.out_channels
        x = x.reshape(B, g, g, p, p, c)
        x = torch.einsum("bhwpqc->bchpwq", x)
        return x.reshape(B, c, g * p, g * p)

    def forward(self, latents, t, text_seq, text_pooled, attn_mask, drop_mask=None):
        """
        latents:    (B, 4, 32, 32) noisy latent z_t
        t:          (B,) in [0,1]
        text_seq:   (B, 77, 768) CLIP token sequence
        text_pooled:(B, 768) CLIP pooled embedding
        attn_mask:  (B, 77) 1 = real token, 0 = pad
        drop_mask:  (B,) bool, True -> replace conditioning with learned null (CFG training)
        """
        B = latents.shape[0]
        if drop_mask is not None:
            drop_mask = drop_mask.view(B, 1, 1)
            text_seq = torch.where(drop_mask, self.null_text_seq.expand(B, -1, -1), text_seq)
            text_pooled = torch.where(drop_mask.view(B, 1), self.null_text_pooled.expand(B, -1), text_pooled)
            attn_mask = torch.where(drop_mask.view(B, 1) > 0, torch.ones_like(attn_mask), attn_mask)

        img = self.patch_embed(latents)  # (B, N_img, hidden)
        txt = self.text_proj(text_seq) + self.text_pos_embed  # (B, 77, hidden)

        c = self.t_embedder(t) + self.pooled_proj(text_pooled)  # (B, hidden)

        N_img = img.shape[1]
        img_mask = torch.ones(B, N_img, device=latents.device, dtype=attn_mask.dtype)
        key_padding_mask = torch.cat([img_mask, attn_mask], dim=1).bool()  # True = keep

        for block in self.blocks:
            img, txt = block(img, txt, c, key_padding_mask)

        out = self.final_layer(img, c)  # (B, N_img, patch*patch*C)
        return self.unpatchify(out)  # (B, 4, 32, 32) predicted velocity


def count_params(model):
    """Total number of parameters (trainable or not)."""
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # Quick shape + param-count sanity check (run on CPU, no data needed).
    m = MMDiT(hidden_size=384, depth=12, num_heads=6)
    print(f"params: {count_params(m) / 1e6:.1f}M")
    B = 2
    z = torch.randn(B, 4, 32, 32)
    t = torch.rand(B)
    seq = torch.randn(B, 77, 768)
    pooled = torch.randn(B, 768)
    mask = torch.ones(B, 77)
    out = m(z, t, seq, pooled, mask)
    print("output shape:", out.shape)
    assert out.shape == z.shape
