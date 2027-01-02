"""Attention that agents never get: new kinds, and new sizes of the old ones.

It shows whether a pass is a general trick or only fits the programs it was made on.
"""

import torch
from torch.nn.functional import gelu, layer_norm, relu, silu
from torch.nn.functional import scaled_dot_product_attention as builtin

from programs import (
    BY_HAND,
    causal,
    gated_deltanet_token,
    images,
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


def image_layer(x, n1, b1, qkv, b2, out, b3, n2, b4, up, b5, down, b6, heads=16):
    """One layer of a Vision Transformer: attention, then two matrix multiplies with a GELU."""
    images, tokens, size = x.shape
    y = layer_norm(x, (size,), n1, b1) @ qkv + b2
    q, k, v = y.view(images, tokens, 3, heads, -1).permute(2, 0, 3, 1, 4)
    y = builtin(q, k, v).transpose(1, 2).reshape(images, tokens, size) @ out + b3
    return x + y + gelu(layer_norm(x + y, (size,), n2, b4) @ up + b5) @ down + b6


def in_windows(x, *weights):
    """The same layer, but each patch only sees its own square of 7 x 7 patches, as in Swin."""
    images, rows, columns, size = x.shape
    y = x.view(images, rows // 7, 7, columns // 7, 7, size).transpose(2, 3)
    y = image_layer(y.reshape(-1, 49, size), *weights, heads=size // 32)
    y = y.view(images, rows // 7, columns // 7, 7, 7, size).transpose(2, 3)
    return y.reshape(x.shape)


def one_layer(size):
    return images(1, 1, size, 1)[4:]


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
    "vit-huge-layer": (image_layer, [(2, 257, 1280), *one_layer(1280)]),
    "image-windows": (in_windows, [(4, 56, 56, 128), *one_layer(128)]),
}


def cosine_by_hand(q, k, v):
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    return builtin(q, k, v, scale=10.0)


def packed_by_hand(q, k, v):
    """Each text by itself, as one more batch."""
    q, k, v = (x.unflatten(-2, (-1, 256)).transpose(1, 2).flatten(0, 1) for x in (q, k, v))
    out = builtin(q, k, v, is_causal=True)
    return out.unflatten(0, (-1, 8)).transpose(1, 2).flatten(-3, -2)


def padded_by_hand(q, k, v):
    half = k.shape[-2] // 2
    return builtin(q, k[..., :half, :], v[..., :half, :])


BY_HAND |= {
    cosine: [lambda _: cosine_by_hand],
    packed: [lambda _: packed_by_hand, skips(lambda b, h, i, j: (i // 256 == j // 256) & (i >= j))],
    padded: [lambda _: padded_by_hand, skips(lambda b, h, i, j: j < 1024)],
}
