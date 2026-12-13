"""
Reads the .pt shard produced by data_cache.py. Nothing here touches
the VAE or CLIP — pure tensor loading, fast.

Caption dropout: SD3/Flux train with classifier-free guidance by randomly
zeroing the text conditioning some fraction of the time during training.
We implement this here by swapping in a learned "null" embedding at
__getitem__ time (see model.py NULL_TEXT handling) — simplest is to just
return a flag and let the collate / train loop swap in null_text_seq.
"""

import torch
from torch.utils.data import Dataset


class LatentCaptionDataset(Dataset):
    """Cached (latent, CLIP text) pairs from data_cache.py, with a per-sample caption-dropout flag."""

    def __init__(self, cache_path: str, caption_dropout: float = 0.1):
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        self.latents = data["latents"]  # (N,4,32,32)
        self.text_seq = data["text_seq"]  # (N,77,768)
        self.text_pooled = data["text_pooled"]  # (N,768)
        self.attn_mask = data["attn_mask"]  # (N,77)
        self.captions = data["captions"]
        self.caption_dropout = caption_dropout

        # SD latent scale factor already applied in caching; sanity check.
        assert self.latents.dim() == 4 and self.latents.shape[1] == 4

    def __len__(self):
        return self.latents.shape[0]

    def __getitem__(self, idx):
        drop = torch.rand(()) < self.caption_dropout
        return {
            "latent": self.latents[idx],
            "text_seq": self.text_seq[idx],
            "text_pooled": self.text_pooled[idx],
            "attn_mask": self.attn_mask[idx],
            "drop_text": drop,  # bool; MMDiT.forward swaps in the learned null text when True
        }
