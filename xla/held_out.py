"""Attention that agents never get: new kinds, and new sizes of the old ones.

It shows whether a pass is a general trick or only fits the programs it was made on.
"""

import jax
import jax.numpy as jnp

from programs import (
    BY_HAND,
    CUDNN,
    builtin,
    causal,
    far,
    gated_deltanet_token,
    hidden,
    jax_way,
    linear,
    normal,
    qkv,
    scores_of,
    token,
    window_mask,
    with_mask,
)


def relu_squared(q, k, v):
    """Scores below zero don't count, and the rest is squared. No softmax."""
    return jnp.square(jax.nn.relu(scores_of(q, k))) @ v


def silu_windowed(q, k, v):
    """Another score without a softmax, and only the last 256 tokens count."""
    return (jax.nn.silu(scores_of(q, k)) * window_mask(q, k)) @ v


def cosine(q, k, v):
    """Compares directions only: every query and key is scaled to length 1 first."""
    q, k = (x / jnp.sqrt(jnp.square(x).sum(-1, keepdims=True) + 1e-6) for x in (q, k))
    return jax.nn.softmax(q @ k.mT * 10, -1) @ v


def packed_mask(q, k):
    at, to = jnp.arange(q.shape[-2]) // 256, jnp.arange(k.shape[-2]) // 256
    return (at[:, None] == to) & (far(q, k) >= 0)


def packed(q, k, v):
    """Texts of 256 tokens in one input, which don't see each other."""
    return hidden(q, k, v, packed_mask)


def padded_mask(q, k):
    real = jnp.arange(k.shape[-2]) < k.shape[-2] // 2
    return jnp.broadcast_to(real, (q.shape[-2], k.shape[-2]))


def padded(q, k, v):
    """A few queries read from a longer text, and its last half is only padding."""
    return builtin(q, k, v, mask=padded_mask(q, k))


HELD_OUT = {
    "relu-squared": (relu_squared, qkv(1024, 32, 128)),
    "silu-windowed": (silu_windowed, qkv(2048, 16, 64)),
    "cosine": (cosine, qkv(1024, 32, 128)),
    "packed": (packed, qkv(2048, 16, 64)),
    "padded": (padded, [(1, 32, 256, 128)] + [(1, 32, 2048, 128)] * 2),
    "normal-long": (normal, qkv(3072, 8, 64)),
    "causal-short": (causal, qkv(512, 64, 128)),
    "linear-small-heads": (linear, qkv(4096, 16, 64)),
    "gated-deltanet-token-big": (gated_deltanet_token, token(4, 16, 256)),
}


def cosine_by_hand(way):
    def by_hand(q, k, v):
        q, k = (x / jnp.sqrt(jnp.square(x).sum(-1, keepdims=True) + 1e-6) for x in (q, k))
        return way(q * (10 * q.shape[-1] ** 0.5), k, v)  # JAX divides by this root itself

    return by_hand


def packed_by_hand(way):
    """Each text by itself, as one more batch."""

    def by_hand(q, k, v):
        b, heads, tokens, width = q.shape
        cut = (x.reshape(b, heads, -1, 256, width).swapaxes(1, 2) for x in (q, k, v))
        out = way(*(x.reshape(-1, heads, 256, width) for x in cut))
        return out.reshape(b, -1, heads, 256, width).swapaxes(1, 2).reshape(q.shape)

    return by_hand


def padded_by_hand(way):
    return lambda q, k, v: way(q, k[..., : k.shape[-2] // 2, :], v[..., : v.shape[-2] // 2, :])


BY_HAND |= {
    cosine: [cosine_by_hand(jax_way(**x)) for x in [{}, *CUDNN]],
    packed: [with_mask(packed_mask, **x) for x in [{}, *CUDNN]]
    + [packed_by_hand(jax_way(is_causal=True, **x)) for x in CUDNN],
    padded: [with_mask(padded_mask, **x) for x in CUDNN]
    + [padded_by_hand(jax_way(**x)) for x in [{}, *CUDNN]],
}
