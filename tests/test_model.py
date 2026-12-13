import pytest
import torch

from model import MMDiT, MMDiTBlock, TimestepEmbedder, count_params, get_2d_sincos_pos_embed, modulate
from tests.conftest import make_batch


def test_default_config_param_count_matches_readme():
    # README / RESULTS.md report 65.1M params for hidden_size=384, depth=12, heads=6.
    model = MMDiT(hidden_size=384, depth=12, num_heads=6)
    assert f"{count_params(model) / 1e6:.1f}M" == "65.1M"


def test_forward_shape_and_adaln_zero_init(tiny_model):
    latents, t, seq, pooled, mask = make_batch()
    out = tiny_model(latents, t, seq, pooled, mask)
    assert out.shape == latents.shape
    # Final layer is zero-initialised, so a fresh model predicts zero velocity.
    assert torch.count_nonzero(out) == 0


def test_blocks_start_as_identity():
    block = MMDiTBlock(hidden_size=32, num_heads=2)
    img, txt, c = torch.randn(2, 16, 32), torch.randn(2, 5, 32), torch.randn(2, 32)
    img_out, txt_out = block(img, txt, c)
    torch.testing.assert_close(img_out, img)
    torch.testing.assert_close(txt_out, txt)


def test_modulate_broadcasts_over_tokens():
    x = torch.ones(2, 3, 4)
    shift, scale = torch.full((2, 4), 1.0), torch.full((2, 4), 2.0)
    torch.testing.assert_close(modulate(x, shift, scale), torch.full((2, 3, 4), 4.0))


def test_unpatchify_places_each_token_in_its_patch(tiny_model):
    g, p, c = tiny_model.grid_size, tiny_model.patch_size, tiny_model.out_channels
    tokens = torch.arange(g * g, dtype=torch.float32).view(1, g * g, 1).expand(1, g * g, p * p * c)
    img = tiny_model.unpatchify(tokens)
    assert img.shape == (1, c, g * p, g * p)
    for i, j in [(0, 0), (0, g - 1), (3, 5), (g - 1, g - 1)]:
        block = img[0, :, i * p : (i + 1) * p, j * p : (j + 1) * p]
        assert torch.all(block == i * g + j)


def test_patch_tokens_follow_unpatchify_order(tiny_model):
    # Token k of PatchEmbed must cover the same spatial patch that unpatchify writes token k to.
    p = tiny_model.patch_size
    conv = tiny_model.patch_embed.proj
    torch.nn.init.zeros_(conv.bias)
    torch.nn.init.constant_(conv.weight, 1.0)
    x = torch.zeros(1, 4, 32, 32)
    x[:, :, 2 * p : 3 * p, 7 * p : 8 * p] = 1.0  # light up patch (row 2, col 7)
    tokens = tiny_model.patch_embed.proj(x).flatten(2).transpose(1, 2)[0, :, 0]
    assert tokens.nonzero().flatten().tolist() == [2 * tiny_model.grid_size + 7]


def test_padded_text_tokens_do_not_affect_image(random_tiny_model):
    latents, t, seq, pooled, mask = make_batch(n_real_tokens=10)
    out = random_tiny_model(latents, t, seq, pooled, mask)
    seq2 = seq.clone()
    seq2[:, 10:] = torch.randn_like(seq2[:, 10:]) * 100
    out2 = random_tiny_model(latents, t, seq2, pooled, mask)
    torch.testing.assert_close(out, out2)
    # ...while real tokens do matter.
    seq3 = seq.clone()
    seq3[:, :10] += 1.0
    assert not torch.allclose(out, random_tiny_model(latents, t, seq3, pooled, mask))


def test_drop_mask_swaps_in_learned_null_conditioning(random_tiny_model):
    m = random_tiny_model
    latents, t, seq, pooled, mask = make_batch(batch_size=3)
    drop = torch.tensor([True, False, True])
    out = m(latents, t, seq, pooled, mask, drop_mask=drop)

    null_seq = m.null_text_seq.expand(3, -1, -1)
    null_pooled = m.null_text_pooled.expand(3, -1)
    out_null = m(latents, t, null_seq, null_pooled, torch.ones_like(mask))
    out_cond = m(latents, t, seq, pooled, mask)

    torch.testing.assert_close(out[drop], out_null[drop])
    torch.testing.assert_close(out[~drop], out_cond[~drop])


def test_output_depends_on_timestep(random_tiny_model):
    latents, t, seq, pooled, mask = make_batch()
    a = random_tiny_model(latents, torch.zeros(2), seq, pooled, mask)
    b = random_tiny_model(latents, torch.ones(2), seq, pooled, mask)
    assert not torch.allclose(a, b)


@pytest.mark.parametrize("dim", [8, 9])
def test_timestep_embedding_shape(dim):
    emb = TimestepEmbedder.timestep_embedding(torch.tensor([0.0, 0.5, 1.0]), dim)
    assert emb.shape == (3, dim)
    assert torch.isfinite(emb).all()


def test_2d_sincos_pos_embed_is_unique_per_position():
    pos = get_2d_sincos_pos_embed(64, 16)
    assert pos.shape == (256, 64)
    assert torch.unique(pos, dim=0).shape[0] == 256
