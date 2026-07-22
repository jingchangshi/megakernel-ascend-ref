"""RoPE frequency precomputation utility."""

from __future__ import annotations

import torch


def prepare_cos_sin_cache(head_dim, max_position_embeddings, rope_theta):
    device = torch.npu.current_device()
    inv_freq = 1.0 / (rope_theta**(torch.arange(0, head_dim, 2).float().to(device) / head_dim))

    t = torch.arange(max_position_embeddings, device=device, dtype=inv_freq.dtype)

    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()
