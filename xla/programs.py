"""Kinds of attention in JAX, written plainly. Nothing in here is tuned for any chip.

Agents practise on these. held_out.py has the ones they don't get. BY_HAND has the fastest way we
know to write one by hand, with JAX's own attention function and NVIDIA's kernel behind it. The
passes are compared with that too, not only with the plain code.
"""

import os
from functools import partial

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # leave memory for other programs
CHIP = os.environ.get("DEV", "CUDA")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_platforms", CHIP.lower())
FLOAT = "f4" if CHIP == "CPU" else "f2"  # this CPU has no fast way to work with 16 bits


def scores_of(q, k):
    return q @ k.mT * q.shape[-1] ** -0.5


def normal(q, k, v):
    return jax.nn.softmax(scores_of(q, k), axis=-1) @ v


def far(q, k):
    """How far back a key is from a query, for every pair."""
    return jnp.arange(q.shape[-2])[:, None] - jnp.arange(k.shape[-2])


def hidden(q, k, v, mask):
    scores = jnp.where(mask(q, k), scores_of(q, k), -jnp.inf)
    return jax.nn.softmax(scores, axis=-1) @ v


def causal_mask(q, k):
    return jnp.tri(q.shape[-2], k.shape[-2], dtype=bool)


def window_mask(q, k, window=256):
    return (far(q, k) >= 0) & (far(q, k) < window)


def causal(q, k, v):
    """Each token only looks at itself and earlier tokens."""
    return hidden(q, k, v, causal_mask)


def sliding_window(q, k, v):
    """Each token looks at the last 256 tokens."""
    return hidden(q, k, v, window_mask)


def builtin(q, k, v, mask=None, **how):
    """JAX's own attention. It wants tokens before heads."""
    q, k, v = (x.swapaxes(1, 2) for x in (q, k, v))
    mask = None if mask is None else mask.reshape((1,) * (4 - mask.ndim) + mask.shape)
    return jax.nn.dot_product_attention(q, k, v, mask=mask, **how).swapaxes(1, 2)


def sliding_window_given(q, k, v):
    """The same, and the mask goes to JAX's own attention."""
    return builtin(q, k, v, mask=window_mask(q, k))


def grouped_query(q, k, v):
    """Several query heads share one key and value head."""
    share = q.shape[1] // k.shape[1]
    return normal(q, jnp.repeat(k, share, 1), jnp.repeat(v, share, 1))


def linear(q, k, v):
    """No softmax: sum up what the keys and values say once, then let every query read it."""
    return jax.nn.softmax(q, -1) @ (jax.nn.softmax(k, -2).mT @ v)


def gated_deltanet_token(q, k, v, state):
    """One token of Gated DeltaNet: fix what the memory says about this key, then read it."""
    state = state * 0.95
    state = state + k.mT @ (v - k @ state) * 0.1
    return q @ state, state


def sigmoid(q, k, v):
    """A sigmoid in place of the softmax, so the scores in a row don't depend on each other."""
    return jax.nn.sigmoid(scores_of(q, k) - 4.0) @ v


def all_masked(q, k, v):
    """Only used to check answers: the first rows may look at nothing, so they become NaN."""
    return hidden(q, k, v, lambda q, k: far(q, k) >= 8)


# name: (function, shapes of its inputs). Shapes are (batch, heads, tokens, numbers per token).
def qkv(tokens, heads, dim, kv_heads=None):
    return [(1, heads, tokens, dim)] + [(1, kv_heads or heads, tokens, dim)] * 2


def token(batch, heads, dim):
    return [(batch, heads, 1, dim)] * 3 + [(batch, heads, dim, dim)]


PRACTICE = {
    "normal": (normal, qkv(1024, 32, 128)),
    "causal": (causal, qkv(1024, 32, 128)),
    "causal-1000-tokens": (causal, qkv(1000, 32, 128)),
    "sliding-window": (sliding_window, qkv(2048, 16, 64)),
    "sliding-window-given": (sliding_window_given, qkv(2048, 16, 64)),
    "grouped-query": (grouped_query, qkv(1024, 32, 128, kv_heads=8)),
    "linear": (linear, qkv(2048, 16, 128)),
    "gated-deltanet-token": (gated_deltanet_token, token(16, 16, 128)),
    "sigmoid": (sigmoid, qkv(1024, 32, 128)),
}
FAMILIES = {}  # groups that a run can work on, with --family
ALL_FAMILIES = {}


def jax_way(**how):
    return lambda q, k, v: builtin(q, k, v, **how)


def with_mask(mask, **how):
    return lambda q, k, v: builtin(q, k, v, mask=mask(q, k), **how)


def grouped_builtin(q, k, v, **how):
    share = q.shape[1] // k.shape[1]
    return builtin(q, jnp.repeat(k, share, 1), jnp.repeat(v, share, 1), **how)


# cuDNN is NVIDIA's library, and JAX can call its attention. A CPU only has JAX's own.
CUDNN = [] if CHIP == "CPU" else [dict(implementation="cudnn")]
WINDOW = dict(is_causal=True, local_window_size=(255, 0))
# {program: the same program, written the fast way}
BY_HAND = {
    normal: [jax_way(**x) for x in [{}, *CUDNN]],
    causal: [jax_way(is_causal=True, **x) for x in [{}, *CUDNN]],
    sliding_window: [jax_way(**WINDOW, **x) for x in [{}, *CUDNN]]
    + [with_mask(window_mask, **x) for x in CUDNN],
    sliding_window_given: [jax_way(**WINDOW, **x) for x in CUDNN]
    + [with_mask(window_mask, **x) for x in CUDNN],
    grouped_query: [partial(grouped_builtin, **x) for x in [{}, *CUDNN]],
}

# Small, medium and awkward sizes. Only checked for right answers, not timed.
SMALL = {
    "normal": (normal, qkv(96, 3, 48)),
    "normal-odd": (normal, qkv(77, 5, 40)),
    "causal": (causal, qkv(130, 2, 36)),
    "causal-384": (causal, qkv(384, 3, 96)),
    "causal-one-head": (causal, qkv(200, 1, 32)),
    "sliding-window": (sliding_window, qkv(300, 3, 32)),
    "sliding-window-640": (sliding_window, qkv(640, 2, 48)),
    "sliding-window-given": (sliding_window_given, qkv(700, 2, 48)),
    "grouped-query": (grouped_query, qkv(128, 6, 40, kv_heads=2)),
    "linear": (linear, qkv(100, 7, 20)),
    "gated-deltanet-token": (gated_deltanet_token, token(3, 5, 24)),
    "sigmoid": (sigmoid, qkv(96, 3, 48)),
}

# Extreme sizes, also run with huge numbers, infinities, NaNs and zeros.
EDGES = {
    "one-token": (normal, qkv(1, 2, 64)),
    "one-number": (normal, qkv(64, 2, 1)),
    "normal-256": (normal, qkv(256, 2, 64)),
    "causal-301": (causal, qkv(301, 2, 60)),
    "sliding-window-700": (sliding_window, qkv(700, 1, 48)),
    "sliding-window-given-700": (sliding_window_given, qkv(700, 1, 48)),
    "all-masked-250": (all_masked, qkv(250, 2, 64)),
    "sigmoid-256": (sigmoid, qkv(256, 2, 64)),
    "linear-256": (linear, qkv(256, 2, 32)),
    "gated-deltanet-token": (gated_deltanet_token, token(2, 2, 32)),
}


def inputs(shapes, dtype=FLOAT, seed=0):
    at = np.random.default_rng(seed)
    return [jnp.asarray(at.normal(size=s).astype("f4")).astype(dtype) for s in shapes]
