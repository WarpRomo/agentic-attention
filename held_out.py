"""Attention that agents never get: new kinds, and new sizes of the old ones.

It shows whether a saved pass is a general trick or only fits the programs it was made on.
"""

from functools import partial

from tinygrad import Tensor, UOp

from programs import (
    cache,
    cached,
    causal,
    gated_deltanet,
    gated_deltanet_token,
    grouped_query,
    linear,
    normal,
    qkv,
    recurrent,
    token,
)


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


# ---- memories that change with every token, written before any agent worked on a language model


def kimi_delta(q, k, v, beta, decay, state):
    """Kimi's version: every number of the memory's keys fades at its own rate."""
    q, k = (x.float() / (x.float().square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    memory, found = state.float(), []
    for t in range(q.shape[2]):
        faded = memory * decay[:, :, t].float().sigmoid().unsqueeze(-2)
        key = k[:, :, t].unsqueeze(-2)
        wrong = v[:, :, t].float().unsqueeze(-1) - (faded * key).sum(-1, keepdim=True)
        memory = faded + wrong * beta[:, :, t].float().sigmoid().reshape(*q.shape[:2], 1, 1) * key
        found.append((memory * q[:, :, t].unsqueeze(-2)).sum(-1))
    return Tensor.stack(*found, dim=2).contiguous(), memory.cast(state.dtype).contiguous()


def retention(q, k, v, state):
    """RetNet's version: old text fades, new text is added, and nothing is corrected."""
    memory, found = state.float(), []
    for t in range(q.shape[2]):
        memory = memory * 0.96875 + v[:, :, t].float().unsqueeze(-1) * k[:, :, t].unsqueeze(-2)
        found.append((memory * q[:, :, t].float().unsqueeze(-2)).sum(-1))
    return Tensor.stack(*found, dim=2).contiguous(), memory.cast(state.dtype).contiguous()


# ---- tables of keys and values, written before any agent worked on them


def ring(q, k, v, keys, values, now):
    """A window over the last tokens. The table is full, and the new token replaces the oldest."""
    at = UOp.variable("at", 0, keys.shape[2] - 1).bind(now % keys.shape[2])
    keys[:, :, at : at + 1].assign(k)
    values[:, :, at : at + 1].assign(v)
    return grouped_query(q, keys, values), keys, values


def own_lengths(q, k, v, keys, values, now):
    """A batch of texts with different lengths. It reads up to the longest, and hides the rest."""
    at = UOp.variable("at", 0, keys.shape[2] - 1).bind(now)
    keys[:, :, at : at + 1].assign(k)
    values[:, :, at : at + 1].assign(v)
    share = q.shape[1] // k.shape[1]
    k, v = (x[:, :, : at + 1].repeat_interleave(share, dim=1) for x in (keys, values))
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    padding = (Tensor.arange(q.shape[0]) * 8).reshape(-1, 1, 1, 1)  # at the start of each text
    real = Tensor.arange(at + 1) >= padding
    return real.where(scores, -float("inf")).softmax(-1) @ v, keys, values


ring.writes = own_lengths.writes = True


def kimi_sizes(batch, heads, tokens, keys, values):
    sizes = recurrent(batch, heads, tokens, keys, values)
    return [*sizes[:4], sizes[0], sizes[5]]


def retention_sizes(batch, heads, tokens, keys, values):
    sizes = recurrent(batch, heads, tokens, keys, values)
    return [*sizes[:3], sizes[5]]


RECURRENT = {
    "gated-deltanet-12": (gated_deltanet, recurrent(1, 32, 12, 128, 128)),
    "gated-deltanet-16-small-heads": (gated_deltanet, recurrent(2, 24, 16, 64, 96)),
    "gated-deltanet-24": (gated_deltanet, recurrent(1, 16, 24, 128, 128)),
    "kimi-delta-16": (kimi_delta, kimi_sizes(1, 16, 16, 128, 128)),
    "retention-16": (retention, retention_sizes(1, 16, 16, 128, 128)),
}
CACHE = {
    "ring": (partial(ring, now=5000), cache(1, 32, 8, 1, 4096, 128)),
    "own-lengths": (partial(own_lengths, now=1500), cache(8, 16, 4, 1, 2048, 64)),
    "cache-other-size": (partial(cached, now=2900), cache(1, 24, 6, 1, 6000, 96)),
    "cache-4-tokens": (partial(cached, now=3001), cache(1, 16, 4, 4, 4096, 128)),
}
# Qwen3.5-4B's real sizes, with 4 of its 32 layers: 3 with Gated DeltaNet and 1 with full attention.
MODEL = dict(
    sizes=dict(num_blocks=4, dim=2560, hidden_dim=9216, n_heads=16, n_kv_heads=4),
    memory=(16, 32, 128),
)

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
