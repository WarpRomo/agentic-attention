"""Whole language models: how fast they read a prompt and write, with and without our passes.

    DEV=CUDA python models.py qwen3.5-0.8b                 our passes, every chunk size
    DEV=CUDA python models.py qwen3.5-0.8b --plain         tinygrad on its own

The sizes are the real ones and the weights are random, so nothing has to be downloaded. The model
itself is tinygrad's, unchanged. Prompts are read in chunks of a fixed size. tinygrad's own default
for this model is 1 token at a time on every chip but AMD's, so each version gets its best size from
the same list, as long as it compiles in time.
"""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from tinygrad import Tensor, TinyJit, UOp, dtypes, nn
from tinygrad.llm.model import SSMConfig, Transformer, TransformerConfig

import compiler

CHUNKS = [16, 32, 64, 128]
COMPILE = 120  # seconds one chunk size may take to compile. Longer isn't practical.
PROMPT, ANSWER = 1024, 32  # tokens to read, and then to write
MODELS = {  # from each model's config.json. Every fourth layer is normal attention.
    "qwen3.5-0.8b": dict(num_blocks=24, dim=1024, hidden_dim=3584, n_heads=8, n_kv_heads=2),
    "qwen3.5-4b-4-layers": None,  # held out
    "tiny": dict(num_blocks=4, dim=64, hidden_dim=96, n_heads=2, n_kv_heads=1),
}
MEMORY = {"qwen3.5-0.8b": (16, 16, 128), "tiny": (2, 2, 32)}  # key heads, value heads, their size
VOCABULARY = {"tiny": 256}  # the others: 248320


def config(name, context=2048):
    vocabulary = VOCABULARY.get(name, 248320)
    if name == "qwen3.5-4b-4-layers":
        from held_out import MODEL

        sizes, (key_heads, value_heads, size) = MODEL["sizes"], MODEL["memory"]
    else:
        sizes, (key_heads, value_heads, size) = MODELS[name], MEMORY[name]
    head = 32 if name == "tiny" else 256
    return TransformerConfig(
        **sizes,
        norm_eps=1e-6,
        vocab_size=vocabulary,
        head_dim=head,
        rope_theta=1e7,
        rope_dim=head // 4,
        v_head_dim=head,
        max_context=context,
        qk_norm=head,
        attn_output_gate=True,
        ssm=SSMConfig(4, size, key_heads, value_heads, value_heads * size, silu_gate=True),
        ssm_layers=tuple((i + 1) % 4 != 0 for i in range(sizes["num_blocks"])),
    )


def build(name, dtype=dtypes.half, **more):
    """The model with random weights, the same ones every time."""
    model = Transformer(config(name, **more))
    model.output.weight = model.token_embd.weight  # they share one table
    block = np.random.default_rng(0).normal(size=4_000_037).astype("f2")
    done = set()
    for key, p in nn.state.get_state_dict(model).items():
        if id(p) in done:
            continue
        done.add(id(p))
        if key.endswith("ssm_a"):  # how fast a head forgets
            w = Tensor.full(p.shape, -0.01).contiguous()
        elif "norm" in key:
            w = Tensor.ones(*p.shape).contiguous()
        elif p.ndim < 2:
            w = Tensor.zeros(*p.shape).contiguous()
        else:  # one random block, repeated. A single big copy crashes Intel's driver.
            n = int(np.prod(p.shape))
            w = Tensor(block).repeat(-(-n // len(block)))[:n].reshape(*p.shape)
            w = (w * p.shape[-1] ** -0.5).cast(dtype)
        p.replace(w.realize())
    return model


def position(model, at):
    return UOp.variable("start_pos", 0, model.max_context - 1).bind(at)


def prompt(count, vocabulary):
    return np.random.default_rng(1).integers(0, vocabulary, count).tolist()


class Reader:
    """Reads a prompt in chunks and writes an answer, always with the likeliest next token."""

    def __init__(self, model, chunk):
        self.model, self.chunk, self.cold = model, chunk, Tensor([0.0])
        self.read_chunk, self.write_one = TinyJit(model.forward), TinyJit(model.forward)

    def step(self, jitted, tokens, at):
        x = Tensor([tokens], dtype=dtypes.int32).realize()
        return jitted(x, self.cold, position(self.model, at))

    def read(self, tokens):
        """Returns the next token. What is left after the last whole chunk goes one by one."""
        whole = len(tokens) // self.chunk * self.chunk if self.chunk > 1 else 0
        for at in range(0, whole, self.chunk):
            out = self.step(self.read_chunk, tokens[at : at + self.chunk], at)
        for at in range(whole, len(tokens)):
            out = self.step(self.write_one, [tokens[at]], at)
        return int(out.item())

    def write(self, token, at, count):
        found = []
        for i in range(count):
            token = int(self.step(self.write_one, [token], at + i).item())
            found.append(token)
        return found


def fingerprint(jitted):
    """Changes if any compiled kernel does. The numbers in names of memory don't count."""
    from tinygrad.uop.ops import Ops

    import measure

    seen = hashlib.sha256()
    for u in jitted.captured.toposort(enter_calls=True):
        if u.op is Ops.PROGRAM and len(u.src) > 2 and isinstance(u.src[2].arg, str):
            if measure.is_gpu_code(u.src[2].arg):
                sizes = [str(x.vmax) for x in u.src[0].toposort() if x.op is Ops.SPECIAL]
                seen.update(f"{u.src[2].arg}{sorted(sizes)}".encode())
    return seen.hexdigest()


def one_size(name, chunk, passes, repeats=5):
    """Compile and time one chunk size. Runs in its own process."""
    model = build(name)
    tokens = prompt(PROMPT, model.config.vocab_size)
    reader = Reader(model, chunk)
    with compiler.use(passes):
        begin = time.time()
        for at in range(3):  # tinygrad compiles for good on the second run
            reader.step(reader.write_one, tokens[:1], at).item()
            if chunk > 1:
                reader.step(reader.read_chunk, tokens[:chunk], at * chunk).item()
        print(f"COMPILED {time.time() - begin:.1f}", flush=True)
    times = []
    for _ in range(repeats + 1):
        begin = time.perf_counter()
        token = reader.read(tokens)
        middle = time.perf_counter()
        reader.write(token, PROMPT, ANSWER)
        times.append((middle - begin, time.perf_counter() - middle))
    read, write = np.median(np.array(times[1:]) * 1000, axis=0).tolist()
    code = dict(write=fingerprint(reader.write_one))
    code["read"] = fingerprint(reader.read_chunk) if chunk > 1 else code["write"]
    print("RESULT " + json.dumps(dict(chunk=chunk, read=read, write=write, code=code)))


def try_size(device, name, chunk, passes):
    """one_size in a new process. Returns its result, or a line on what went wrong."""
    command = [sys.executable, __file__, name, "--chunk", str(chunk)]
    command += ["--passes", str(passes)] if passes else ["--plain"]
    env = os.environ | {"DEV": device, "TUPLE_ORDER": "0"}  # else Python gives up on big kernels
    with tempfile.TemporaryFile("w+", encoding="utf-8") as output:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=output)
        end, compiled, text = time.time() + COMPILE + 60, None, ""  # 60 to make the weights
        while process.poll() is None:
            time.sleep(0.5)
            output.seek(0)
            text = output.read()
            compiled = compiled or ("COMPILED" in text and time.time())
            if time.time() > (compiled + 300 if compiled else end):
                process.kill()
                process.wait()
                return "too slow to run" if compiled else f"not compiled after {COMPILE} seconds"
        output.seek(0)
        lines = output.read().splitlines()
    found = [json.loads(x[7:]) for x in lines if x.startswith("RESULT ")]
    if not found:
        return "crashed: " + " ".join(x for x in lines[-3:] if not x.startswith("compiling"))[-300:]
    found[0]["compile_seconds"] = [float(x[9:]) for x in lines if x.startswith("COMPILED ")][0]
    return found[0]


def every_size(device, name, passes, chunks=CHUNKS):
    """{chunk size: result}. Stops at the first one that doesn't compile in time."""
    found = {}
    for chunk in chunks:
        found[chunk] = try_size(device, name, chunk, passes)
        if isinstance(found[chunk], str):
            break
    return found


def best(sizes):
    """The fastest result for reading, or None."""
    return min(
        (r for r in sizes.values() if isinstance(r, dict)), key=lambda r: r["read"], default=None
    )


def compare(device, name, versions, known=None, repeats=3):
    """Times in ms for reading and writing, for {version: folder of passes or None}.

    Every version gets its best chunk size. Then they take turns, each time in a new process.
    known has the result per chunk size for versions where we already looked for the best one.
    """
    known = known or {}
    sizes = {v: known.get(v) or every_size(device, name, p) for v, p in versions.items()}
    fastest = {v: best(s) for v, s in sizes.items()}
    if missing := [v for v, r in fastest.items() if r is None]:
        return None, f"No chunk size worked for {missing[0]}: {sizes[missing[0]]}", sizes
    runs = {v: [] for v in versions}
    for _ in range(repeats):
        for v, passes in versions.items():
            again = try_size(device, name, fastest[v]["chunk"], passes)
            if isinstance(again, str):
                return None, f"{v}, chunks of {fastest[v]['chunk']}: {again}", sizes
            runs[v].append(again)
    times = {
        what: {v: round(float(np.median([r[what] for r in runs[v]])), 4) for v in versions}
        for what in ("read", "write")
    }
    if {"before", "after"} <= set(versions):  # the same code can't be faster or slower
        old, new = fastest["before"], fastest["after"]
        for what in times:
            if old["code"][what] == new["code"][what] and (
                what == "write" or old["chunk"] == new["chunk"]
            ):
                times[what]["after"] = times[what]["before"]
    return times, None, sizes


def per_second(times):
    """Tokens per second from the times of compare()."""
    count = dict(read=PROMPT, write=ANSWER)
    return {w: {v: round(count[w] * 1000 / ms, 1) for v, ms in t.items()} for w, t in times.items()}


def show_sizes(sizes):
    text = "| Tokens at once | Tokens per second | Compile time |\n|---|---|---|\n"
    for chunk, r in sizes.items():
        if isinstance(r, str):
            text += f"| {chunk} | {r} | |\n"
        else:
            text += (
                f"| {chunk} | {PROMPT * 1000 / r['read']:.0f} | {r['compile_seconds']:.0f} s |\n"
            )
    return text


def steps(name, chunk, passes):
    """Every kernel of one step in the middle of a text: reading a chunk, or writing if it's 1.

    Kernels with the same code are added up, because every layer has the same ones.
    """
    import measure

    model = build(name)
    tokens = Tensor([prompt(chunk, model.config.vocab_size)], dtype=dtypes.int32).realize()
    cold = Tensor([0.0]).realize()
    for at in (0, chunk):  # makes the memories, so they aren't part of the step
        model.forward(tokens, cold, position(model, at)).realize()

    def one_step():
        return model.forward(tokens, cold, position(model, PROMPT))

    grouped = {}
    for s in measure.steps(one_step, [], passes, launches=5):
        same = grouped.setdefault((s["name"], s["code"]), s | dict(ms=0.0, count=0))
        same["ms"] += s["ms"]
        same["count"] += 1
    return list(grouped.values())


# ---- answers


def logits(model, tokens, at):
    """The scores of every possible next token, instead of only the likeliest."""
    x = model.token_embd(tokens).float()
    for block in model.blk:
        x, *_ = block(x, (position(model, at),), None, tokens, None)
    return model.output(model.output_norm(x[:, -1:])).float()


def tiny_answers(chunk, seed=0):
    """A very small model reads two chunks and writes two tokens. (function, its inputs)"""
    model = build("tiny", context=128)
    names, weights = zip(*nn.state.get_state_dict(model).items(), strict=True)
    tokens = [int(x) for x in np.random.default_rng(seed).integers(0, 256, 2 * chunk + 2)]

    def fn(*weights):
        fresh = Transformer(config("tiny", context=128))
        fresh.output.weight = fresh.token_embd.weight
        table = dict(zip(names, weights, strict=True))
        for key, p in nn.state.get_state_dict(fresh).items():
            p.replace(table[key])
        found = []
        for at in (0, chunk, 2 * chunk, 2 * chunk + 1):
            some = tokens[at : at + (chunk if at < 2 * chunk else 1)]
            found.append(logits(fresh, Tensor([some], dtype=dtypes.int32), at).realize())
        return tuple(found)

    return fn, list(weights)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--passes", type=Path, default=compiler.HERE / "passes")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--chunk", type=int, help="only this size, in this process")
    a = parser.parse_args()
    passes = None if a.plain else a.passes
    if a.chunk:
        with contextlib.suppress(KeyboardInterrupt):
            one_size(a.model, a.chunk, compiler.saved(passes) if passes else [])
        return
    sizes = every_size(os.environ["DEV"], a.model, passes, [1, *CHUNKS])
    print(show_sizes(sizes))
    if fastest := best(sizes):
        print(f"Writing: {ANSWER * 1000 / fastest['write']:.0f} tokens per second")


if __name__ == "__main__":
    main()
