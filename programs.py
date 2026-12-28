"""Kinds of attention, written plainly. Nothing in here is tuned for any chip.

Agents see PRACTICE. HELD_OUT is only used afterwards, to see whether the passes carry over.
"""

from tinygrad import Tensor, dtypes


def normal(q, k, v):
    return (q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5).softmax(-1) @ v


def causal(q, k, v):
    """Each token only looks at itself and earlier tokens."""
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    allowed = Tensor.ones(q.shape[-2], k.shape[-2], dtype=dtypes.bool).tril()
    return allowed.where(scores, -float("inf")).softmax(-1) @ v


def sliding_window(q, k, v, window=256):
    """Each token looks at the last `window` tokens."""
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    ones = Tensor.ones(q.shape[-2], k.shape[-2], dtype=dtypes.bool)
    return (ones.tril() & ones.triu(1 - window)).where(scores, -float("inf")).softmax(-1) @ v


def linear(q, k, v):
    """No softmax: sum up what the keys and values say once, then let every query read it."""
    q, k = q.softmax(-1), k.softmax(-2)
    return q @ (k.transpose(-1, -2) @ v)


def gated_deltanet_token(q, k, v, state):
    """One token of Gated DeltaNet: fix what the memory says about this key, then read it."""
    state = state * 0.95
    wrong = v - k @ state
    state = state + k.transpose(-1, -2) @ wrong * 0.1
    return (q @ state).cat(state, dim=-2)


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


# name: (function, shapes of its inputs). Shapes are (batch, heads, tokens, numbers per token).
def qkv(tokens, heads, dim, kv_heads=None):
    return [(1, heads, tokens, dim)] + [(1, kv_heads or heads, tokens, dim)] * 2


def token(batch, heads, dim):
    return [(batch, heads, 1, dim)] * 3 + [(batch, heads, dim, dim)]


PRACTICE = {
    "normal": (normal, qkv(1024, 32, 128)),
    "normal-small-heads": (normal, qkv(1024, 64, 64)),
    "causal": (causal, qkv(1024, 32, 128)),
    "sliding-window": (sliding_window, qkv(2048, 16, 64)),
    "linear": (linear, qkv(2048, 16, 128)),
    "gated-deltanet-token": (gated_deltanet_token, token(16, 16, 128)),
}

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


def inputs(shapes, seed=0):
    Tensor.manual_seed(seed)
    return [Tensor.randn(*s, dtype=dtypes.float).cast(dtypes.half).realize() for s in shapes]
