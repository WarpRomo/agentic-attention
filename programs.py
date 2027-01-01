"""Kinds of attention, written plainly. Nothing in here is tuned for any chip.

Agents practise on these. held_out.py has the ones they don't get.
"""

from functools import partial

from tinygrad import Tensor, UOp, dtypes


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


def grouped_query(q, k, v):
    """Several query heads share one key and value head."""
    share = q.shape[1] // k.shape[1]
    k, v = (x.repeat_interleave(share, dim=1) for x in (k, v))
    return normal(q, k, v)


def linear(q, k, v):
    """No softmax: sum up what the keys and values say once, then let every query read it."""
    q, k = q.softmax(-1), k.softmax(-2)
    return q @ (k.transpose(-1, -2) @ v)


def gated_deltanet_token(q, k, v, state):
    """One token of Gated DeltaNet: fix what the memory says about this key, then read it."""
    state = state * 0.95
    wrong = v - k @ state
    state = state + k.transpose(-1, -2) @ wrong * 0.1
    return q @ state, state


def gated_deltanet(q, k, v, beta, decay, state):
    """Many tokens of Gated DeltaNet, the way tinygrad's language models write it: every token
    changes the memory that the next one reads. beta and decay have a number per head and token."""
    q, k = (x.float() / (x.float().square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    q, k, v = q.unsqueeze(-2), k.unsqueeze(-2), v.float().unsqueeze(-1)
    beta, decay = (x.float().sigmoid().unsqueeze(-1).unsqueeze(-1) for x in (beta, decay))
    memory, found = state.float(), []
    for t in range(q.shape[2]):
        faded = memory * decay[:, :, t]
        wrong = (v[:, :, t] - (faded * k[:, :, t]).sum(-1, keepdim=True)) * beta[:, :, t]
        memory = faded + wrong * k[:, :, t]
        found.append((memory * q[:, :, t]).sum(-1))
    return Tensor.stack(*found, dim=2).contiguous(), memory.cast(state.dtype).contiguous()


def joined(q, k, v):
    """Only used to check answers: results glued together, which makes loops run behind an `if`."""
    a, b = q @ k.transpose(-1, -2) @ v, q[:, :, :1] @ k.transpose(-1, -2) @ v
    return b.cat(a, b, dim=-2)


def all_masked(q, k, v):
    """Only used to check answers: the first rows may look at nothing, so they become NaN."""
    scores = q @ k.transpose(-1, -2)
    late = Tensor.ones(q.shape[-2], k.shape[-2], dtype=dtypes.bool).tril(-8)
    return late.where(scores, -float("inf")).softmax(-1) @ v


def cached(q, k, v, keys, values, now):
    """New tokens join a text of `now` tokens: their keys and values are saved in a table with room
    for more, then they read all that is filled. `now` is only known when the program runs, so one
    program does for every length. That's how language models write one token after another."""
    at = UOp.variable("at", 0, keys.shape[2] - q.shape[2]).bind(now)
    until = at + q.shape[2]
    keys[:, :, at:until].assign(k)
    values[:, :, at:until].assign(v)
    share = q.shape[1] // k.shape[1]
    k, v = (x[:, :, :until].repeat_interleave(share, dim=1) for x in (keys, values))
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    if q.shape[2] > 1:
        rows, columns = Tensor.arange(q.shape[2]).reshape(-1, 1), Tensor.arange(until)
        scores = (columns <= rows + at).where(scores, -float("inf"))
    return scores.softmax(-1) @ v, keys, values


cached.writes = True  # it changes its inputs, so every test needs its own copy of them


def cache(batch, heads, kv_heads, tokens, room, size):
    """Sizes for cached: q, k, v of the new tokens, and the tables."""
    new, table = (batch, kv_heads, tokens, size), (batch, kv_heads, room, size)
    return [(batch, heads, tokens, size), new, new, table, table]


# name: (function, shapes of its inputs). Shapes are (batch, heads, tokens, numbers per token).
def qkv(tokens, heads, dim, kv_heads=None):
    return [(1, heads, tokens, dim)] + [(1, kv_heads or heads, tokens, dim)] * 2


def token(batch, heads, dim):
    return [(batch, heads, 1, dim)] * 3 + [(batch, heads, dim, dim)]


def recurrent(batch, heads, tokens, keys, values):
    """Sizes for gated_deltanet: q, k, v, beta, decay and the memory."""
    qk = (batch, heads, tokens, keys)
    each = (batch, heads, tokens)
    return [qk, qk, (batch, heads, tokens, values), each, each, (batch, heads, values, keys)]


PRACTICE = {
    "normal": (normal, qkv(1024, 32, 128)),
    "normal-small-heads": (normal, qkv(1024, 64, 64)),
    "causal": (causal, qkv(1024, 32, 128)),
    "sliding-window": (sliding_window, qkv(2048, 16, 64)),
    "grouped-query": (grouped_query, qkv(1024, 32, 128, kv_heads=8)),
    "linear": (linear, qkv(2048, 16, 128)),
    "gated-deltanet-token": (gated_deltanet_token, token(16, 16, 128)),
}
FIRST_SEVEN = list(
    PRACTICE
)  # averages use these, so every version is compared on the same programs
# Added before round 4: real prompts are rarely a multiple of 16 tokens long.
PRACTICE["causal-1000-tokens"] = (causal, qkv(1000, 32, 128))

# Groups that a run can work on, with --family. Then their average speedup counts.
FAMILIES = {
    "recurrent": {
        "gated-deltanet-16": (gated_deltanet, recurrent(1, 16, 16, 128, 128)),
        "gated-deltanet-8": (gated_deltanet, recurrent(2, 32, 8, 64, 64)),
    },
    "cache": {  # some new tokens join a table that is partly filled
        "cache-1-token": (partial(cached, now=4000), cache(1, 32, 8, 1, 8192, 128)),
        "cache-1-token-nearly-full": (partial(cached, now=8100), cache(1, 32, 8, 1, 8192, 128)),
        "cache-8-tokens": (partial(cached, now=4000), cache(1, 32, 8, 8, 8192, 128)),
        "cache-8-tokens-all-heads": (partial(cached, now=3000), cache(1, 32, 32, 8, 4096, 128)),
    },
}
ALL_FAMILIES = {name: x for family in FAMILIES.values() for name, x in family.items()}
if len(ALL_FAMILIES | PRACTICE) < sum(map(len, (PRACTICE, *FAMILIES.values()))):
    raise ValueError("Two timed programs have the same name")

# Small, medium and awkward sizes. Only checked for right answers, not timed.
SMALL = {
    "normal": (normal, qkv(96, 3, 48)),
    "normal-odd": (normal, qkv(77, 5, 40)),
    "causal": (causal, qkv(130, 2, 36)),
    "sliding-window": (sliding_window, qkv(300, 3, 32)),
    "grouped-query": (grouped_query, qkv(128, 6, 40, kv_heads=2)),
    "linear": (linear, qkv(100, 7, 20)),
    "normal-256": (normal, qkv(256, 2, 64)),
    "causal-384": (causal, qkv(384, 3, 96)),
    "sliding-window-640": (sliding_window, qkv(640, 2, 48)),
    "linear-512": (linear, qkv(512, 2, 32)),
    "joined": (joined, qkv(256, 2, 64)),
    "gated-deltanet-token": (gated_deltanet_token, token(3, 5, 24)),
    "gated-deltanet-8": (gated_deltanet, recurrent(1, 4, 8, 32, 32)),
    "gated-deltanet-16": (gated_deltanet, recurrent(2, 2, 16, 64, 32)),
    "gated-deltanet-13": (gated_deltanet, recurrent(1, 3, 13, 24, 40)),
}


# Extreme sizes, also run with huge numbers, infinities, NaNs and zeros.
EDGES = {
    "one-token": (normal, qkv(1, 2, 64)),
    "two-tokens-causal": (causal, qkv(2, 1, 32)),
    "one-number": (normal, qkv(64, 2, 1)),
    "normal-256": (normal, qkv(256, 2, 64)),
    "causal-256": (causal, qkv(256, 2, 64)),
    "sliding-window-320": (sliding_window, qkv(320, 1, 48)),
    "all-masked": (all_masked, qkv(256, 2, 64)),
    "normal-250": (normal, qkv(250, 2, 64)),
    "causal-301": (causal, qkv(301, 2, 60)),
    "sliding-window-330": (sliding_window, qkv(330, 1, 48)),
    "all-masked-250": (all_masked, qkv(250, 2, 64)),
    "grouped-query-128": (grouped_query, qkv(128, 4, 32, kv_heads=2)),
    "linear-256": (linear, qkv(256, 2, 32)),
    "gated-deltanet-token": (gated_deltanet_token, token(2, 2, 32)),
    "gated-deltanet-8": (gated_deltanet, recurrent(1, 2, 8, 32, 32)),
}


def inputs(shapes, dtype=dtypes.half):
    Tensor.manual_seed(0)
    return [Tensor.randn(*s, dtype=dtypes.float).cast(dtype).realize() for s in shapes]
