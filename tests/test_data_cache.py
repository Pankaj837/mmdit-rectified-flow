from types import SimpleNamespace

import pytest
import torch
from PIL import Image

for mod in ("datasets", "diffusers", "transformers"):
    pytest.importorskip(mod)

import data_cache  # noqa: E402


class FakeDist:
    def __init__(self, x):
        self.x = x

    def sample(self):
        return self.x[:, :1].expand(-1, 4, -1, -1)[:, :, ::8, ::8]


FAKE_VAE = SimpleNamespace(
    encode=lambda x: SimpleNamespace(latent_dist=FakeDist(x)),
    config=SimpleNamespace(scaling_factor=0.18215),
)


class _Encoding(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, captions, **kwargs):
        assert kwargs["max_length"] == data_cache.MAX_TOKENS and kwargs["truncation"]
        mask = torch.zeros(len(captions), data_cache.MAX_TOKENS, dtype=torch.long)
        for i, cap in enumerate(captions):
            mask[i, : len(cap.split()) + 2] = 1  # BOS + words + EOS
        return _Encoding(input_ids=torch.zeros_like(mask), attention_mask=mask)


def fake_text_encoder(input_ids, attention_mask):
    b = input_ids.shape[0]
    return SimpleNamespace(last_hidden_state=torch.ones(b, 77, 768), pooler_output=torch.ones(b, 768))


def test_transform_resizes_crops_and_normalizes():
    img = Image.new("RGB", (300, 200), color=(255, 0, 128))
    x = data_cache.get_transform(64)(img)
    assert x.shape == (3, 64, 64)
    assert x.min() >= -1.0 and x.max() <= 1.0
    torch.testing.assert_close(x[:, 0, 0], torch.tensor([1.0, -1.0, 128 / 255 * 2 - 1]))


def test_encode_images_applies_scaling_factor():
    lat = data_cache.encode_images(FAKE_VAE, torch.ones(2, 3, 64, 64), "cpu", torch.float32)
    assert lat.shape == (2, 4, 8, 8)
    torch.testing.assert_close(lat, torch.full_like(lat, 0.18215))


def test_encode_text_returns_sequence_pooled_and_mask():
    seq, pooled, mask = data_cache.encode_text(FakeTokenizer(), fake_text_encoder, ["a b", "c"], "cpu", torch.float32)
    assert seq.shape == (2, 77, 768) and pooled.shape == (2, 768)
    assert mask.sum(1).tolist() == [4, 3]


def test_encode_split_batches_everything_including_the_remainder():
    examples = [{"image": Image.new("L", (80, 64), color=i * 20), "text": f"pokemon {i}"} for i in range(5)]
    examples[3] = {"image": examples[3]["image"], "caption": "uses the caption column"}
    out = data_cache.encode_split(
        examples,
        FAKE_VAE,
        FakeTokenizer(),
        fake_text_encoder,
        data_cache.get_transform(64),
        batch_size=2,
        device="cpu",
        dtype=torch.float32,
    )
    assert out["latents"].shape == (5, 4, 8, 8)
    assert out["text_seq"].shape == (5, 77, 768)
    assert out["text_pooled"].shape == (5, 768)
    assert out["attn_mask"].shape == (5, 77)
    assert out["captions"] == ["pokemon 0", "pokemon 1", "pokemon 2", "uses the caption column", "pokemon 4"]
