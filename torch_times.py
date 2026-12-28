"""Time the same attention in PyTorch. Runs in PyTorch's own environment; evaluate.py calls it.

Softmax attention is timed both with scaled_dot_product_attention and written out, and the faster
one counts. (On Intel, the built-in one gets slow when it's handed a mask.)
"""

import argparse
import json
import statistics
import time
from functools import partial


def alternate(runs, seconds=1.5, rounds=15):
    """Median wall-clock ms of each function in `runs`. They take turns, after a warm-up."""
    warm, times = time.time() + seconds, {name: [] for name in runs}
    while len(times[name := next(iter(runs))]) < rounds:
        now = {}
        for name, call in runs.items():
            call()  # what ran just before matters, so the first run isn't timed
            begin = time.perf_counter()
            call()
            now[name] = (time.perf_counter() - begin) * 1000
        if time.time() > warm:
            for name, ms in now.items():
                times[name].append(ms)
    return {name: statistics.median(t) for name, t in times.items()}


def torch_times(device, unseen=False):
    import torch
    from torch.nn.functional import scaled_dot_product_attention as attention

    def shape(tokens, heads, dim, kv_heads=None):
        return [(1, heads, tokens, dim)] + [(1, kv_heads or heads, tokens, dim)] * 2

    def written_out(q, k, v, attn_mask=None, is_causal=False, scale=None):
        scores = q @ k.transpose(-1, -2) * (scale or q.shape[-1] ** -0.5)
        if is_causal:
            attn_mask = torch.ones(*scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
        if attn_mask is not None:
            added = attn_mask.dtype != torch.bool
            scores = scores + attn_mask if added else scores.masked_fill(~attn_mask, -float("inf"))
        return scores.softmax(-1) @ v

    def causal(q, k, v, attention=attention):
        return attention(q, k, v, is_causal=True)

    def window(q, k, v, attention=attention):
        ones = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device)
        return attention(q, k, v, attn_mask=ones.tril() & ones.triu(1 - 256))

    def linear(q, k, v):
        return q.softmax(-1) @ (k.softmax(-2).transpose(-1, -2) @ v)

    def token(q, k, v, state):
        state = state * 0.95
        state = state + k.transpose(-1, -2) @ (v - k @ state) * 0.1
        return q @ state, state

    def normal(q, k, v, attention=attention):
        return attention(q, k, v)

    def grouped(q, k, v, attention=attention):
        share = q.shape[1] // k.shape[1]
        return attention(q, k.repeat_interleave(share, 1), v.repeat_interleave(share, 1))

    def alibi(q, k, v, attention=attention):
        at, heads = torch.arange(q.shape[-2], device=q.device, dtype=q.dtype), q.shape[1]
        slope = 2.0 ** (-8 * torch.arange(1, heads + 1, device=q.device, dtype=q.dtype) / heads)
        far = (at[:, None] - at[None]).abs()
        return attention(q, k, v, attn_mask=-slope.view(1, -1, 1, 1) * far)

    def cosine(q, k, v, attention=attention):
        q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
        return attention(q, k, v, scale=10.0)

    def cross(q, k, v, attention=attention):
        real = torch.arange(k.shape[-2], device=q.device) < k.shape[-2] - 100
        return attention(q, k, v, attn_mask=real.expand(q.shape[-2], -1))

    def sigmoid(q, k, v):
        return (q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5 - 4.0).sigmoid() @ v

    practice = {
        "normal": (normal, shape(1024, 32, 128)),
        "normal-small-heads": (normal, shape(1024, 64, 64)),
        "causal": (causal, shape(1024, 32, 128)),
        "causal-1000-tokens": (causal, shape(1000, 32, 128)),
        "sliding-window": (window, shape(2048, 16, 64)),
        "grouped-query": (grouped, shape(1024, 32, 128, 8)),
        "linear": (linear, shape(2048, 16, 128)),
        "gated-deltanet-token": (token, [(16, 16, 1, 128)] * 3 + [(16, 16, 128, 128)]),
    }
    held_out = {
        "cosine": (cosine, shape(1024, 32, 128)),
        "cross": (cross, [(1, 32, 256, 128)] + [(1, 32, 2048, 128)] * 2),
        "alibi": (alibi, shape(1024, 32, 64)),
        "sigmoid": (sigmoid, shape(1024, 32, 128)),
        "normal-long": (normal, shape(3072, 8, 64)),
        "normal-odd-size": (normal, shape(1152, 24, 96)),
        "causal-short": (causal, shape(512, 64, 128)),
        "linear-small-heads": (linear, shape(4096, 16, 64)),
        "gated-deltanet-token-big": (token, [(4, 16, 1, 256)] * 3 + [(4, 16, 256, 256)]),
    }
    results = {}
    for program, (fn, shapes) in (held_out if unseen else practice).items():
        args = [torch.randn(*s, dtype=torch.half, device=device) for s in shapes]

        ways = {"torch": fn}
        if fn in (normal, causal, window, grouped, alibi, cosine, cross):
            ways["written out"] = partial(fn, attention=written_out)

        def timed(fn, args=args):
            out = fn(*args)
            # Reading a number forces a real wait. torch.xpu.synchronize() can return too early.
            (out[0] if isinstance(out, tuple) else out).flatten()[-1].item()

        ms = alternate({way: partial(timed, f) for way, f in ways.items()})
        results[program] = round(min(ms.values()), 4)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cuda", "xpu"])
    parser.add_argument("--held-out", action="store_true")
    a = parser.parse_args()
    print(json.dumps(torch_times(a.device, a.held_out)))
