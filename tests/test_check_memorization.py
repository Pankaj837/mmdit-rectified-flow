import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from check_memorization import nearest_training_distance, sample_for_captions, seen_captions  # noqa: E402
from dataset import LatentCaptionDataset  # noqa: E402


def test_seen_captions_ignores_case_and_spacing():
    assert seen_captions(["A red  bird", "a blue fish"], ["a red bird", "a green cat"]) == [True, False]


def test_nearest_training_distance_finds_copies():
    g = torch.Generator().manual_seed(0)
    train = torch.randn(20, 4, 32, 32, generator=g)
    query = torch.stack([train[7] + 0.01 * torch.randn(4, 32, 32, generator=g), torch.randn(4, 32, 32, generator=g)])
    dist, idx = nearest_training_distance(query, train)
    assert idx[0] == 7 and dist[0] < 0.02
    assert dist[1] > 1.2  # two independent Gaussian latents are about sqrt(2) norms apart


def test_sampling_covers_every_caption_in_order_and_is_seeded(cache_dir, random_tiny_model):
    val = LatentCaptionDataset(str(cache_dir / "val.pt"), caption_dropout=0.0)
    a = sample_for_captions(random_tiny_model, val, "cpu", num_steps=2, batch_size=2, seed=0)
    b = sample_for_captions(random_tiny_model, val, "cpu", num_steps=2, batch_size=2, seed=0)
    assert a.shape == val.latents.shape and torch.equal(a, b)
