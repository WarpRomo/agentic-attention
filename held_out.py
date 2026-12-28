"""Attention that agents never get: new kinds, and new sizes of the old ones.

It shows whether a saved pass is a general trick or only fits the programs it was made on.
"""

from tinygrad import Tensor

from programs import causal, gated_deltanet_token, linear, normal, qkv, token


def alibi(q, k, v):
    """Scores drop with distance, at a different rate for each head. No other position signal."""
    n, heads = q.shape[-2], q.shape[1]
    at = Tensor.arange(n, dtype=q.dtype)
    distance = (at.reshape(n, 1) - at.reshape(1, n)).abs()
    slope = (2.0 ** (-8 * (Tensor.arange(heads) + 1) / heads)).cast(q.dtype).reshape(1, heads, 1, 1)
    return (q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5 - slope * distance).softmax(-1) @ v


def sigmoid_attention(q, k, v):
    """A sigmoid in place of the softmax, so the scores in a row don't depend on each other."""
    return (q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5 - 4.0).sigmoid() @ v


def cosine(q, k, v):
    """Compares directions only: every query and key is scaled to length 1 first."""
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    return (q @ k.transpose(-1, -2) * 10).softmax(-1) @ v


def cross(q, k, v):
    """A few queries read from a longer text, which some padding at the end is hidden from."""
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    real = Tensor.arange(k.shape[-2]) < k.shape[-2] - 100
    return real.where(scores, -float("inf")).softmax(-1) @ v


HELD_OUT = {
    "cosine": (cosine, qkv(1024, 32, 128)),
    "cross": (cross, [(1, 32, 256, 128)] + [(1, 32, 2048, 128)] * 2),
    "alibi": (alibi, qkv(1024, 32, 64)),
    "sigmoid": (sigmoid_attention, qkv(1024, 32, 128)),
    "normal-long": (normal, qkv(3072, 8, 64)),
    "normal-odd-size": (normal, qkv(1152, 24, 96)),
    "causal-short": (causal, qkv(512, 64, 128)),
    "linear-small-heads": (linear, qkv(4096, 16, 64)),
    "gated-deltanet-token-big": (gated_deltanet_token, token(4, 16, 256)),
}
