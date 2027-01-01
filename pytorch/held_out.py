"""Attention that agents never get: new kinds, and new sizes of the old ones.

It shows whether a pass is a general trick or only fits the programs it was made on.
"""

import torch
from torch.nn.functional import relu, silu
from torch.nn.functional import scaled_dot_product_attention as builtin

from programs import (
    BY_HAND,
    causal,
    gated_deltanet_token,
    linear,
    normal,
    ones,
    qkv,
    scores_of,
    sigmoid,
    skips,
    token,
    window_mask,
)


def relu_squared(q, k, v):
    """Scores below zero don't count, and the rest is squared. No softmax."""
    return relu(scores_of(q, k)).square() @ v


def silu_windowed(q, k, v):
    """Another score without a softmax, and only the last 256 tokens count."""
    return (silu(scores_of(q, k)) * window_mask(q, k)) @ v


def cosine(q, k, v):
    """Compares directions only: every query and key is scaled to length 1 first."""
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    return (q @ k.transpose(-1, -2) * 10).softmax(-1) @ v


def packed(q, k, v):
    """Texts of 256 tokens in one input, which don't see each other."""
    at = torch.arange(q.shape[-2], device=q.device) // 256
    mask = (at[:, None] == at[None]) & ones(q, k).tril()
    return scores_of(q, k).masked_fill(~mask, -float("inf")).softmax(-1) @ v


def padded(q, k, v):
    """A few queries read from a longer text, and its last half is only padding."""
    real = torch.arange(k.shape[-2], device=q.device) < k.shape[-2] // 2
    mask = real.expand(q.shape[-2], -1)
    return builtin(q, k, v, attn_mask=mask)


HELD_OUT = {
    "relu-squared": (relu_squared, qkv(1024, 32, 128)),
    "silu-windowed": (silu_windowed, qkv(2048, 16, 64)),
    "sigmoid-long": (sigmoid, qkv(3072, 8, 64)),
    "sigmoid-odd-size": (sigmoid, qkv(1100, 24, 96)),
    "cosine": (cosine, qkv(1024, 32, 128)),
    "packed": (packed, qkv(2048, 16, 64)),
    "padded": (padded, [(1, 32, 256, 128)] + [(1, 32, 2048, 128)] * 2),
    "normal-long": (normal, qkv(3072, 8, 64)),
    "causal-short": (causal, qkv(512, 64, 128)),
    "linear-small-heads": (linear, qkv(4096, 16, 64)),
    "gated-deltanet-token-big": (gated_deltanet_token, token(4, 16, 256)),
}


def cosine_by_hand(q, k, v):
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    return builtin(q, k, v, scale=10.0)


BY_HAND |= {
    cosine: [lambda _: cosine_by_hand],
    packed: [skips(lambda b, h, i, j: (i // 256 == j // 256) & (i >= j))],
    padded: [skips(lambda b, h, i, j: j < 1024)],
}
