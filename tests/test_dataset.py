import torch

from dataset import LatentCaptionDataset
from tests.conftest import write_fake_cache


def test_items_have_expected_keys_and_shapes(tmp_path):
    ds = LatentCaptionDataset(str(write_fake_cache(tmp_path / "train.pt", n=6)), caption_dropout=0.0)
    assert len(ds) == 6
    item = ds[2]
    assert item["latent"].shape == (4, 32, 32)
    assert item["text_seq"].shape == (77, 768)
    assert item["text_pooled"].shape == (768,)
    assert item["attn_mask"].shape == (77,)
    assert item["drop_text"].dtype == torch.bool
    assert ds.captions[2] == "caption 2"


def test_caption_dropout_extremes(tmp_path):
    path = str(write_fake_cache(tmp_path / "train.pt", n=4))
    never = LatentCaptionDataset(path, caption_dropout=0.0)
    always = LatentCaptionDataset(path, caption_dropout=1.0)
    assert not any(bool(never[i]["drop_text"]) for i in range(4))
    assert all(bool(always[i]["drop_text"]) for i in range(4))


def test_caption_dropout_rate_is_roughly_respected(tmp_path):
    ds = LatentCaptionDataset(str(write_fake_cache(tmp_path / "train.pt", n=4)), caption_dropout=0.1)
    torch.manual_seed(0)
    rate = sum(bool(ds[i % 4]["drop_text"]) for i in range(4000)) / 4000
    assert 0.07 < rate < 0.13
