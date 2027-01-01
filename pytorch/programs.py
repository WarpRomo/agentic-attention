"""Kinds of attention in PyTorch, written plainly. Nothing in here is tuned for any chip.

Agents practise on these. held_out.py has the ones they don't get. BY_HAND has the fastest way we
know to write one by hand, with PyTorch's own attention functions. The passes are compared with that
too, not only with the plain code.
"""

from functools import partial

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.nn.functional import gelu, layer_norm
from torch.nn.functional import scaled_dot_product_attention as builtin

DEVICE = "cuda"


def scores_of(q, k):
    return q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5


def normal(q, k, v):
    return scores_of(q, k).softmax(-1) @ v


def ones(q, k):
    return torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device)


def causal(q, k, v):
    """Each token only looks at itself and earlier tokens."""
    return scores_of(q, k).masked_fill(~ones(q, k).tril(), -float("inf")).softmax(-1) @ v


def window_mask(q, k, window=256):
    return ones(q, k).tril() & ones(q, k).triu(1 - window)


def sliding_window(q, k, v):
    """Each token looks at the last 256 tokens."""
    return scores_of(q, k).masked_fill(~window_mask(q, k), -float("inf")).softmax(-1) @ v


def sliding_window_given(q, k, v):
    """The same, the way most models do it: the mask goes to PyTorch's own attention."""
    return builtin(q, k, v, attn_mask=window_mask(q, k))


def grouped_query(q, k, v):
    """Several query heads share one key and value head."""
    share = q.shape[1] // k.shape[1]
    return normal(q, k.repeat_interleave(share, 1), v.repeat_interleave(share, 1))


def linear(q, k, v):
    """No softmax: sum up what the keys and values say once, then let every query read it."""
    return q.softmax(-1) @ (k.softmax(-2).transpose(-1, -2) @ v)


def gated_deltanet_token(q, k, v, state):
    """One token of Gated DeltaNet: fix what the memory says about this key, then read it."""
    state = state * 0.95
    state = state + k.transpose(-1, -2) @ (v - k @ state) * 0.1
    return q @ state, state


def sigmoid(q, k, v):
    """A sigmoid in place of the softmax, so the scores in a row don't depend on each other."""
    return (scores_of(q, k) - 4.0).sigmoid() @ v


def sigmoid_causal(q, k, v):
    return ((scores_of(q, k) - 4.0).sigmoid() * ones(q, k).tril()) @ v


def vit(patches, embed, first, places, *weights):
    """A whole Vision Transformer, from the patches of some images to its last layer's numbers."""
    x = patches @ embed
    x = torch.cat([first.expand(x.shape[0], 1, -1), x], 1) + places
    images, tokens, size = x.shape
    for i in range(0, len(weights), 12):
        n1, b1, qkv, b2, out, b3, n2, b4, up, b5, down, b6 = weights[i : i + 12]
        y = layer_norm(x, (size,), n1, b1) @ qkv + b2
        q, k, v = y.view(images, tokens, 3, -1, 64).permute(2, 0, 3, 1, 4)
        y = builtin(q, k, v).transpose(1, 2).reshape(images, tokens, size)
        x = x + y @ out + b3
        x = x + gelu(layer_norm(x, (size,), n2, b4) @ up + b5) @ down + b6
    return x


def all_masked(q, k, v):
    """Only used to check answers: the first rows may look at nothing, so they become NaN."""
    return scores_of(q, k).masked_fill(~ones(q, k).tril(-8), -float("inf")).softmax(-1) @ v


# name: (function, shapes of its inputs). Shapes are (batch, heads, tokens, numbers per token).
def qkv(tokens, heads, dim, kv_heads=None):
    return [(1, heads, tokens, dim)] + [(1, kv_heads or heads, tokens, dim)] * 2


def token(batch, heads, dim):
    return [(batch, heads, 1, dim)] * 3 + [(batch, heads, dim, dim)]


def images(count, tokens, size, layers):
    """What vit() needs. 768 numbers are one patch: 16 x 16 pixels in 3 colors."""
    norm, same = [(size,), (size,)], [(size, size), (size,)]
    mlp = [(size, 4 * size), (4 * size,), (4 * size, size), (size,)]
    layer = [*norm, (size, 3 * size), (3 * size,), *same, *norm, *mlp]
    start = [(count, tokens - 1, 768), (768, size), (1, 1, size), (tokens, size)]
    return start + layer * layers


PRACTICE = {
    "normal": (normal, qkv(1024, 32, 128)),
    "causal": (causal, qkv(1024, 32, 128)),
    "causal-1000-tokens": (causal, qkv(1000, 32, 128)),
    "sliding-window": (sliding_window, qkv(2048, 16, 64)),
    "sliding-window-given": (sliding_window_given, qkv(2048, 16, 64)),
    "grouped-query": (grouped_query, qkv(1024, 32, 128, kv_heads=8)),
    "linear": (linear, qkv(2048, 16, 128)),
    "gated-deltanet-token": (gated_deltanet_token, token(16, 16, 128)),
}

# Groups that a run can work on, with --family. Then their average speedup counts.
FAMILIES = {
    "sigmoid": {
        "sigmoid": (sigmoid, qkv(1024, 32, 128)),
        "sigmoid-small-heads": (sigmoid, qkv(1024, 64, 64)),
        "sigmoid-causal": (sigmoid_causal, qkv(1024, 32, 128)),
    },
    "vit": {  # Base with 224 x 224 pixels, one image of it, and a quarter of Large
        "vit-base": (vit, images(8, 197, 768, 12)),
        "vit-base-one-image": (vit, images(1, 197, 768, 12)),
        "vit-large-6-layers": (vit, images(4, 257, 1024, 6)),
    },
}
ALL_FAMILIES = {name: x for family in FAMILIES.values() for name, x in family.items()}


def skips(visible):
    """FlexAttention with a mask. visible(batch, head, query, key) says what a query may see."""

    def make(shapes):
        blocks = create_block_mask(visible, None, None, shapes[0][-2], shapes[1][-2], DEVICE)
        return lambda q, k, v: flex_attention(q, k, v, block_mask=blocks)

    return make


def grouped_builtin(q, k, v):
    share = q.shape[1] // k.shape[1]
    return builtin(q, k.repeat_interleave(share, 1), v.repeat_interleave(share, 1))


# {program: functions that take the shapes and return the same program, written the fast way}
BY_HAND = {
    normal: [lambda _: builtin],
    causal: [lambda _: partial(builtin, is_causal=True)],
    sliding_window: [skips(lambda b, h, i, j: (i >= j) & (i - j < 256))],
    sliding_window_given: [skips(lambda b, h, i, j: (i >= j) & (i - j < 256))],
    grouped_query: [lambda _: grouped_builtin],
}

# Small, medium and awkward sizes. Only checked for right answers, not timed.
SMALL = {
    "normal": (normal, qkv(96, 3, 48)),
    "normal-odd": (normal, qkv(77, 5, 40)),
    "causal": (causal, qkv(130, 2, 36)),
    "causal-384": (causal, qkv(384, 3, 96)),
    "sliding-window": (sliding_window, qkv(300, 3, 32)),
    "sliding-window-640": (sliding_window, qkv(640, 2, 48)),
    "sliding-window-given": (sliding_window_given, qkv(700, 2, 48)),
    "grouped-query": (grouped_query, qkv(128, 6, 40, kv_heads=2)),
    "linear": (linear, qkv(100, 7, 20)),
    "gated-deltanet-token": (gated_deltanet_token, token(3, 5, 24)),
    "sigmoid": (sigmoid, qkv(96, 3, 48)),
    "sigmoid-odd": (sigmoid, qkv(77, 5, 40)),
    "sigmoid-causal": (sigmoid_causal, qkv(130, 2, 36)),
    "vit": (vit, images(2, 50, 128, 2)),
    "vit-odd": (vit, images(3, 37, 192, 1)),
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
    "sigmoid-one-token": (sigmoid, qkv(1, 2, 64)),
    "sigmoid-causal-301": (sigmoid_causal, qkv(301, 2, 60)),
    "linear-256": (linear, qkv(256, 2, 32)),
    "gated-deltanet-token": (gated_deltanet_token, token(2, 2, 32)),
    "vit-17": (vit, images(1, 17, 64, 1)),
}


def inputs(shapes, dtype=torch.half, seed=0):
    """Random numbers. A table of weights gets small ones, so a deep model's don't grow."""
    at = torch.Generator(DEVICE).manual_seed(seed)
    found = [torch.randn(s, generator=at, device=DEVICE) for s in shapes]
    return [(x / x.shape[0] ** 0.5 if x.ndim == 2 else x).to(dtype) for x in found]
