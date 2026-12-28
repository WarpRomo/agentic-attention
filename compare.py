"""Compare ours with plain tinygrad, tinygrad's BEAM search and PyTorch, by wall-clock time.

    DEV=CL python compare.py tinygrad --out results/x.json       plain, BEAM and ours
    python compare.py torch --device xpu --out results/x.json    adds PyTorch, in its own environment

PyTorch gets its own best route: scaled_dot_product_attention where that fits, plain code elsewhere.
"""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path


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


def with_tinygrad(beam, held_out, only):
    import contextlib

    import tinygrad
    from tinygrad import Device, TinyJit
    from tinygrad.helpers import Context

    import compiler
    import programs

    if held_out:
        from held_out import HELD_OUT as suite
    else:
        suite = programs.PRACTICE
    ways = {"plain": ([], 0), "ours": (compiler.saved(), 0)} | (
        {"beam": ([], beam)} if beam else {}
    )
    results = {}
    for program, (fn, shapes) in suite.items():
        if only and program not in only:
            continue
        args, runs, compile_seconds = programs.inputs(shapes), {}, {}
        for way, (passes, width) in ways.items():
            begin = time.time()
            search = Context(BEAM=width) if width else contextlib.nullcontext()
            with compiler.use(passes), search:
                for copy in range(3):  # each has its own memory, see measure.py
                    jitted = TinyJit(fn)
                    for _ in range(3):
                        jitted(*args)
                    if copy == 0:
                        compile_seconds[way] = round(time.time() - begin, 1)

                    def call(jitted=jitted, args=args):
                        jitted(*args)
                        Device[Device.DEFAULT].synchronize()

                    runs[way, copy] = call
        ms = alternate(runs)
        results[program] = {
            way: round(statistics.median(ms[way, c] for c in range(3)), 3) for way in ways
        }
        results[program]["compile_seconds"] = compile_seconds
        print(program, results[program], flush=True)
    versions = {"tinygrad": tinygrad.__version__ if hasattr(tinygrad, "__version__") else "0.15.0"}
    return results, versions | {"beam_width": beam}


def with_torch(device, held_out, only):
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

    def alibi(q, k, v):
        at, heads = torch.arange(q.shape[-2], device=q.device, dtype=q.dtype), q.shape[1]
        slope = 2.0 ** (-8 * torch.arange(1, heads + 1, device=q.device, dtype=q.dtype) / heads)
        far = (at[:, None] - at[None]).abs()
        return attention(q, k, v, attn_mask=-slope.view(1, -1, 1, 1) * far)

    def cosine(q, k, v):
        q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
        return attention(q, k, v, scale=10.0)

    def cross(q, k, v):
        real = torch.arange(k.shape[-2], device=q.device) < k.shape[-2] - 100
        return attention(q, k, v, attn_mask=real.expand(q.shape[-2], -1))

    def sigmoid(q, k, v):
        return (q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5 - 4.0).sigmoid() @ v

    practice = {
        "normal": (attention, shape(1024, 32, 128)),
        "normal-small-heads": (attention, shape(1024, 64, 64)),
        "causal": (causal, shape(1024, 32, 128)),
        "sliding-window": (window, shape(2048, 16, 64)),
        "grouped-query": (grouped, shape(1024, 32, 128, 8)),
        "linear": (linear, shape(2048, 16, 128)),
        "gated-deltanet-token": (token, [(16, 16, 1, 128)] * 3 + [(16, 16, 128, 128)]),
    }
    unseen = {
        "cosine": (cosine, shape(1024, 32, 128)),
        "cross": (cross, [(1, 32, 256, 128)] + [(1, 32, 2048, 128)] * 2),
        "alibi": (alibi, shape(1024, 32, 64)),
        "sigmoid": (sigmoid, shape(1024, 32, 128)),
        "normal-long": (attention, shape(3072, 8, 64)),
        "normal-odd-size": (attention, shape(1152, 24, 96)),
        "causal-short": (causal, shape(512, 64, 128)),
        "linear-small-heads": (linear, shape(4096, 16, 64)),
        "gated-deltanet-token-big": (token, [(4, 16, 1, 256)] * 3 + [(4, 16, 256, 256)]),
    }
    sync = torch.cuda.synchronize if device == "cuda" else torch.xpu.synchronize
    results = {}
    for program, (fn, shapes) in (unseen if held_out else practice).items():
        if only and program not in only:
            continue
        args = [torch.randn(*s, dtype=torch.half, device=device) for s in shapes]

        def call(fn=fn, args=args):
            fn(*args)
            sync()

        results[program] = {"torch": round(alternate({"torch": call})["torch"], 3)}
        print(program, results[program], flush=True)
    return results, {"torch": torch.__version__}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("what", choices=["tinygrad", "torch"])
    parser.add_argument("--device", choices=["cuda", "xpu"], default="cuda")
    parser.add_argument("--beam", type=int, default=0, help="search width, 0 to leave BEAM out")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.what == "torch":
        results, versions = with_torch(a.device, a.held_out, a.only)
    else:
        results, versions = with_tinygrad(a.beam, a.held_out, a.only)
    if a.out:
        old = json.loads(a.out.read_text()) if a.out.exists() else {"programs": {}, "versions": {}}
        for program, r in results.items():
            old["programs"].setdefault(program, {}).update(r)
        old["versions"] |= versions | {"system": platform.platform()}
        a.out.parent.mkdir(exist_ok=True)
        a.out.write_text(json.dumps(old, indent=1) + "\n")


if __name__ == "__main__":
    main()
