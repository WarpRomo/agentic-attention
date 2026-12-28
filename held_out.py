"""Attention that agents never get: new kinds, and new sizes of the old ones.

It shows whether a saved pass is a general trick or only fits the programs it was made on.
"""

from tinygrad import Tensor

from programs import causal, gated_deltanet_token, linear, normal, qkv, token


def grouped_query(q, k, v):
    """Several query heads share one key and value head."""
    share = q.shape[1] // k.shape[1]
    k, v = (x.repeat_interleave(share, dim=1) for x in (k, v))
    return normal(q, k, v)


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


HELD_OUT = {
    "grouped-query": (grouped_query, qkv(1024, 32, 128, kv_heads=8)),
    "alibi": (alibi, qkv(1024, 32, 64)),
    "sigmoid": (sigmoid_attention, qkv(1024, 32, 128)),
    "normal-long": (normal, qkv(3072, 8, 64)),
    "normal-odd-size": (normal, qkv(1152, 24, 96)),
    "causal-short": (causal, qkv(512, 64, 128)),
    "linear-small-heads": (linear, qkv(4096, 16, 64)),
    "gated-deltanet-token-big": (gated_deltanet_token, token(4, 16, 256)),
}
