"""Time the same attention in PyTorch. Runs in PyTorch's own environment; evaluate.py calls it.

PyTorch gets its best route: scaled_dot_product_attention where that fits, plain code elsewhere.
"""

import argparse
import json
import statistics
import time


def alternate(runs, seconds=1.5, rounds=15):
    """Median wall-clock ms of each function in `runs`. They take turns, after a warm-up."""
    warm, times = time.time() + seconds, {name: [] for name in runs}
    while len(times[name := next(iter(runs))]) < rounds:
        now = {}
        for name, call in runs.items():
            begin = time.perf_counter()
            call()
            now[name] = (time.perf_counter() - begin) * 1000
        if time.time() > warm:
            for name, ms in now.items():
                times[name].append(ms)
    return {name: statistics.median(t) for name, t in times.items()}


def torch_times(device):
    import torch
    from torch.nn.functional import scaled_dot_product_attention as attention

    def shape(tokens, heads, dim, kv_heads=None):
        return [(1, heads, tokens, dim)] + [(1, kv_heads or heads, tokens, dim)] * 2

    def causal(q, k, v):
        return attention(q, k, v, is_causal=True)

    def window(q, k, v):
        ones = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device)
        return attention(q, k, v, attn_mask=ones.tril() & ones.triu(1 - 256))

    def linear(q, k, v):
        return q.softmax(-1) @ (k.softmax(-2).transpose(-1, -2) @ v)

    def token(q, k, v, state):
        state = state * 0.95
        state = state + k.transpose(-1, -2) @ (v - k @ state) * 0.1
        return q @ state, state

    def grouped(q, k, v):
        share = q.shape[1] // k.shape[1]
        return attention(q, k.repeat_interleave(share, 1), v.repeat_interleave(share, 1))

    practice = {
        "normal": (attention, shape(1024, 32, 128)),
        "normal-small-heads": (attention, shape(1024, 64, 64)),
        "causal": (causal, shape(1024, 32, 128)),
        "sliding-window": (window, shape(2048, 16, 64)),
        "grouped-query": (grouped, shape(1024, 32, 128, 8)),
        "linear": (linear, shape(2048, 16, 128)),
        "gated-deltanet-token": (token, [(16, 16, 1, 128)] * 3 + [(16, 16, 128, 128)]),
    }
    results = {}
    for program, (fn, shapes) in practice.items():
        args = [torch.randn(*s, dtype=torch.half, device=device) for s in shapes]

        def call(fn=fn, args=args):
            out = fn(*args)
            # Reading a number forces a real wait. torch.xpu.synchronize() can return too early.
            (out[0] if isinstance(out, tuple) else out).flatten()[-1].item()

        results[program] = round(alternate({"torch": call})["torch"], 4)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cuda", "xpu"])
    a = parser.parse_args()
    print(json.dumps(torch_times(a.device)))
