"""Whole language models: how fast they read a prompt and write, with and without our passes.

    DEV=CUDA python models.py qwen3.5-0.8b                 our passes, every chunk size
    DEV=CUDA python models.py qwen3.5-0.8b --plain         tinygrad on its own
    DEV=CUDA python models.py qwen3.5-0.8b --weights x.gguf --chunk 16
                                    the real weights: do we write the same text as plain tinygrad?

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
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from tinygrad import Tensor, TinyJit, UOp, dtypes, nn
from tinygrad.helpers import GlobalCounters
from tinygrad.llm.model import SSMConfig, Transformer, TransformerConfig

import compiler

CHUNKS = [16, 32, 64, 128]
COMPILE = 120  # seconds one chunk size may take to compile. Longer isn't practical.
TOGETHER = 2  # models that compile side by side. More may not fit in the memory of an 8 GB GPU
TIMED = ("read", "short", "write")
SLOWER = 1.15  # if known code is this much slower than last time, the times don't count
PROMPT, ANSWER = 1024, 32  # tokens to read, and then to write
SHORT = 120  # a prompt that doesn't fill a large chunk: 64 + 32 + 16 + 8 single tokens
NAMES = dict(
    read=f"reading {PROMPT} tokens", short=f"reading {SHORT} tokens", write=f"writing {ANSWER}"
)
MODELS = {  # from each model's config.json. Every fourth layer is normal attention.
    "qwen3.5-0.8b": dict(num_blocks=24, dim=1024, hidden_dim=3584, n_heads=8, n_kv_heads=2),
    "qwen3.5-4b-4-layers": None,  # held out
    # Not a real model. It's here so that a change can't be good for the first one's sizes only.
    "other-sizes": dict(num_blocks=4, dim=3072, hidden_dim=8192, n_heads=12, n_kv_heads=4),
    "tiny": dict(num_blocks=4, dim=64, hidden_dim=96, n_heads=2, n_kv_heads=1),
    "tiny-shared": dict(num_blocks=4, dim=64, hidden_dim=96, n_heads=4, n_kv_heads=2),
}
# Key heads, value heads, and their size
MEMORY = {
    "qwen3.5-0.8b": (16, 16, 128),
    "other-sizes": (8, 16, 128),
    "tiny": (2, 2, 32),
    "tiny-shared": (2, 2, 32),
}
GUARD = "other-sizes"  # while a model is made faster, this one must not get slower
VOCABULARY = {"tiny": 256, "tiny-shared": 256}  # the others: 248320


def config(name, context=2048, **other):
    vocabulary = VOCABULARY.get(name, 248320)
    if name == "qwen3.5-4b-4-layers":
        from held_out import MODEL

        sizes, (key_heads, value_heads, size) = MODEL["sizes"], MODEL["memory"]
    else:
        sizes, (key_heads, value_heads, size) = MODELS[name], MEMORY[name]
    head = 32 if name in VOCABULARY else 256
    sizes = sizes | dict(vocab_size=vocabulary) | other
    return TransformerConfig(
        **sizes,
        norm_eps=1e-6,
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
    return ready(model)


def real(path, context=2048):
    """The model from a .gguf file, and what the file says about it."""
    model, about = Transformer.from_gguf(path, max_context=context, realize=True)
    return ready(model), about


def ready(model):
    """Reads one token, which makes the model's memories. tinygrad 0.15.0 hangs on NVIDIA if the
    first thing Qwen3.5-0.8B reads is a chunk."""
    model.forward(Tensor([[0]], dtype=dtypes.int32), Tensor([0.0]), position(model, 0)).realize()
    return model


def position(model, at):
    return UOp.variable("start_pos", 0, model.max_context - 1).bind(at)


def prompt(count, vocabulary):
    return np.random.default_rng(1).integers(0, vocabulary, count).tolist()


class Reader:
    """Reads a prompt in chunks and writes an answer, always with the likeliest next token.

    What is left after the last whole chunk goes in smaller chunks, and the very last tokens one by
    one. With 128 at once, 1,000 tokens would otherwise end with 104 single ones, which took longer
    than all the rest. Filling up the chunk isn't safe: a recurrent memory would remember it.
    """

    def __init__(self, model, chunk):
        self.model, self.chunk, self.cold = model, chunk, Tensor([0.0])
        sizes = [chunk, *(c for c in reversed(CHUNKS) if c < chunk)] if chunk > 1 else []
        self.readers = {size: TinyJit(model.forward) for size in sizes}
        self.write_one = TinyJit(model.forward)

    def step(self, jitted, tokens, at):
        x = Tensor([tokens], dtype=dtypes.int32).realize()
        return jitted(x, self.cold, position(self.model, at))

    def read(self, tokens):
        """Returns the next token."""
        at = 0
        for size, jitted in [*self.readers.items(), (1, self.write_one)]:
            while len(tokens) - at >= size:
                out = self.step(jitted, tokens[at : at + size], at)
                at += size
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


def clock(reader, tokens, repeats=5):
    """Median ms to read these tokens, and to write an answer after them."""
    times = []
    for _ in range(repeats + 1):
        begin = time.perf_counter()
        token = reader.read(tokens)
        middle = time.perf_counter()
        reader.write(token, len(tokens), ANSWER)
        times.append((middle - begin, time.perf_counter() - middle))
    return np.median(np.array(times[1:]) * 1000, axis=0).tolist()


def one_size(name, chunk, passes, lengths=(), weights=None, wait=False):
    """Compile and time one chunk size, and the smaller ones it needs. Runs in its own process.

    read: a prompt that fills whole chunks. short: one that doesn't, and needs every smaller size.
    lengths: other prompt lengths to read too. weights: a .gguf file, instead of random ones.
    wait: time it once for every line of input, so that another process can choose when.
    """
    model = real(weights)[0] if weights else build(name)
    print("BUILT", flush=True)
    tokens = prompt(PROMPT, model.config.vocab_size)
    reader = Reader(model, chunk)
    with compiler.use(passes):
        begin = time.time()
        for at in range(3):  # tinygrad compiles for good on the second run
            reader.step(reader.write_one, tokens[:1], at).item()
            for size, jitted in reader.readers.items():
                reader.step(jitted, tokens[:size], at * size).item()
        print(f"COMPILED {time.time() - begin:.1f}", flush=True)
    for _ in sys.stdin if wait else [None]:
        read, write = clock(reader, tokens)
        code = dict(write=fingerprint(reader.write_one))
        codes = [fingerprint(j) for j in reader.readers.values()] or [code["write"]]
        code |= dict(read=codes[0], short=[*codes, code["write"]])
        short = clock(reader, tokens[:SHORT])[0]
        result = dict(chunk=chunk, read=read, short=short, write=write, code=code)
        result["memory_gb"] = round(GlobalCounters.mem_used / 1e9, 3)  # with state and kernels' own
        if lengths:
            result["lengths"] = {n: clock(reader, tokens[:n], 3)[0] for n in lengths}
        print("RESULT " + json.dumps(result), flush=True)


def try_size(device, name, chunk, passes, lengths=(), weights=None):
    """one_size in a new process, on a quiet GPU. Returns its result, or what went wrong."""
    return try_sizes(device, name, [(chunk, passes)], lengths, weights)[0]


def try_sizes(device, name, jobs, lengths=(), weights=None):
    """try_size for a list of (chunk, passes), TOGETHER at a time.

    They compile side by side, which is most of the work and only needs the processor. Then each is
    timed alone, while the others wait. Compiling next to a timing would make it up to 8% slower.
    The first one of a pair is still a few percent slower than a model that is by itself, so this is
    for finding the best chunk size, and not for deciding which version is faster.
    """
    import improve

    found = []
    for at in range(0, len(jobs), TOGETHER):
        group = jobs[at : at + TOGETHER]
        starts = [Start(device, name, *job, lengths, weights, len(group)) for job in group]
        try:
            problems = [start.compile() for start in starts]
            for start, problem in zip(starts, problems, strict=True):
                found.append(problem or improve.undisturbed(start.time))
        finally:
            for start in starts:
                start.end()
    return found


def so_far(output):
    """What a process wrote into a file up to now. A seek would also move the place it writes to."""
    return os.pread(output.fileno(), os.fstat(output.fileno()).st_size, 0).decode(errors="replace")


class Start:
    """A new process that compiles a model, and times it each time we ask."""

    def __init__(self, device, name, chunk, passes, lengths, weights, others):
        command = [sys.executable, __file__, name, "--chunk", str(chunk), "--wait"]
        command += ["--lengths", *map(str, lengths)] if lengths else []
        command += ["--speed", "--weights", str(weights)] if weights else []
        command += ["--passes", str(passes)] if passes else ["--plain"]
        env = os.environ | {
            "DEV": device,
            "TUPLE_ORDER": "0",
        }  # else Python gives up on big kernels
        self.limit = COMPILE if others == 1 else COMPILE * 1.5  # they slow each other down a bit
        self.output = tempfile.TemporaryFile("w+", encoding="utf-8")  # noqa: SIM115
        self.process = subprocess.Popen(
            command, env=env, stdin=subprocess.PIPE, stdout=self.output, stderr=self.output
        )
        self.began = time.time()

    def lines(self, word):
        return [x for x in so_far(self.output).splitlines() if x.startswith(word)]

    def wait_for(self, word, count, seconds):
        """Waits for so many lines that start with a word. Returns "late", "crashed" or None."""
        end = time.time() + seconds
        while len(self.lines(word)) < count:
            if self.process.poll() is not None:
                return None if len(self.lines(word)) >= count else "crashed"
            if time.time() > end:
                return "late"
            time.sleep(0.2)
        return None

    def crash(self):
        lines = so_far(self.output).splitlines()[-3:]
        return "crashed: " + " ".join(x for x in lines if not x.startswith("compiling"))[-300:]

    def compile(self):
        """Returns what went wrong, or None."""
        problem = self.wait_for("BUILT", 1, self.began + 120 - time.time())  # to make the weights
        problem = problem or self.wait_for("COMPILED ", 1, self.limit)
        if problem == "late":
            self.end()
            return f"not compiled after {self.limit:.0f} seconds"
        return self.crash() if problem else None

    def time(self):
        count = len(self.lines("RESULT ")) + 1
        try:
            self.process.stdin.write(b"go\n")
            self.process.stdin.flush()
        except OSError:
            return self.crash()
        if problem := self.wait_for("RESULT ", count, 300):
            self.end()
            return "too slow to run" if problem == "late" else self.crash()
        result = json.loads(self.lines("RESULT ")[-1].removeprefix("RESULT "))
        result["compile_seconds"] = float(self.lines("COMPILED ")[0].split()[1])
        return result

    def end(self):
        self.process.kill()
        self.process.wait()


def every_size(device, name, passes, chunks=CHUNKS):
    """{chunk size: result}. Stops at the first one that doesn't compile in time."""
    found, most = {}, TOGETHER if passes else 1  # plain tinygrad soon takes too long to compile
    for at in range(0, len(chunks), most):
        some = chunks[at : at + most]
        results = try_sizes(device, name, [(chunk, passes) for chunk in some])
        for chunk, result in zip(some, results, strict=True):
            found[chunk] = result
            if isinstance(result, str):
                return found
    return found


def best(sizes):
    """The fastest result for reading, or None."""
    return min(
        (r for r in sizes.values() if isinstance(r, dict)), key=lambda r: r["read"], default=None
    )


def same_code(device, name, versions, known):
    """If `after` runs the same code as `before`, the results per size of both. Otherwise None.

    One start with the largest chunk shows it, because that compiles every smaller one too. Without
    this, a change that doesn't touch the model took 10 to 20 starts to tell us that it's as fast.
    """
    if not {"before", "after"} <= set(versions):
        return None
    largest = CHUNKS[-1]
    old = known.get("before") or {largest: try_size(device, name, largest, versions["before"])}
    if not isinstance(old.get(largest), dict) or best(old)["chunk"] != largest:
        return None
    new = try_size(device, name, largest, versions["after"])
    if isinstance(new, str) or new["code"] != old[largest]["code"]:
        return None
    return {"before": old, "after": old}


def compare(device, name, versions, known=None, repeats=3, close=None):
    """Times in ms for reading and writing, for {version: folder of passes or None}.

    Every version gets its best chunk size. Then they take turns, each time in a new process.
    known has the result per chunk size for versions where we already looked for the best one.
    close(times) says if a result is too near a limit. Then everyone gets twice as many runs more,
    and all of them count. Returns the times, what went wrong, the results per size, and every run.
    """
    known = known or {}
    if sizes := same_code(device, name, versions, known):
        ms = best(sizes["before"])
        return {w: dict.fromkeys(("before", "after"), ms[w]) for w in TIMED}, None, sizes, {}
    sizes = {v: known.get(v) or every_size(device, name, p) for v, p in versions.items()}
    fastest = {v: best(s) for v, s in sizes.items()}
    if missing := [v for v, r in fastest.items() if r is None]:
        return None, f"No chunk size worked for {missing[0]}: {sizes[missing[0]]}", sizes, {}
    runs, order = {w: {v: [] for v in versions} for w in TIMED}, list(versions)

    def run(times):
        """Every version so many times, in a new order each time. Returns a problem or None."""
        for _ in range(times):
            random.shuffle(order)
            for v in order:
                again = try_size(device, name, fastest[v]["chunk"], versions[v])
                if isinstance(again, str):
                    return f"{v}, chunks of {fastest[v]['chunk']}: {again}"
                for what in TIMED:
                    runs[what][v].append(round(again[what], 3))
        return None

    def middle():
        times = {w: {v: round(float(np.median(r)), 4) for v, r in runs[w].items()} for w in TIMED}
        if {"before", "after"} <= set(versions):  # the same code can't be faster or slower
            old, new = (fastest[v]["code"] for v in ("before", "after"))
            for what in [w for w in TIMED if old[w] == new[w]]:
                times[what]["after"] = times[what]["before"]
        return times

    for _ in range(5):
        for what in TIMED:
            runs[what] = {v: [] for v in versions}
        if problem := run(repeats):
            return None, problem, sizes, runs
        times = middle()
        # The same code as last time should take as long as last time.
        slow = max((times[w][v] / fastest[v][w] for v in known for w in times), default=1)
        if slow < SLOWER:
            break
        print(f"{slow:.2f}x as slow as last time, so something disturbed it. Again.", flush=True)
    else:
        return None, "The times kept changing. Is something else using the GPU?", sizes, runs
    if close and close(times):
        if problem := run(2 * repeats):
            return None, problem, sizes, runs
        times = middle()
    return times, None, sizes, runs


def per_second(times):
    """Tokens per second from the times of compare()."""
    count = dict(read=PROMPT, short=SHORT, write=ANSWER)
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

    Kernels with the same code are added up, because every layer has the same ones. Launching a
    kernel alone costs time that a whole step doesn't pay, since tinygrad sends them all at once.
    The fastest kernel does almost nothing else, so its time is taken off every launch.
    """
    import measure

    model = build(name)
    tokens = Tensor([prompt(chunk, model.config.vocab_size)], dtype=dtypes.int32).realize()
    cold = Tensor([0.0]).realize()

    def one_step():
        return model.forward(tokens, cold, position(model, PROMPT))

    found = measure.steps(one_step, [], passes, together=True)
    launch = min(s["ms"] / s["count"] for s in found)
    return [s | dict(ms=s["ms"] - launch * s["count"]) for s in found]


# ---- answers


def logits(model, tokens, at):
    """The scores of every possible next token, instead of only the likeliest."""
    x = model.token_embd(tokens).float()
    for block in model.blk:
        x, *_ = block(x, (position(model, at),), None, tokens, None)
    return model.output(model.output_norm(x[:, -1:])).float()


def tiny_answers(name, chunk, seed=0):
    """A very small model reads two chunks and writes two tokens. (function, its inputs)"""
    model = build(name, context=128)
    names, weights = zip(*nn.state.get_state_dict(model).items(), strict=True)
    tokens = [int(x) for x in np.random.default_rng(seed).integers(0, 256, 2 * chunk + 2)]

    def fn(*weights):
        fresh = Transformer(config(name, context=128))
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


TEXTS = [
    "The old lighthouse had been dark for twenty years when Mara found the key. It "
    "was under a stone by the door, wrapped in a page from a diary. She read the "
    "first line twice, and then she",
    "def merge(left, right):\n"
    "    '''Merge two sorted lists into one sorted list.'''\n"
    "    result = []\n"
    "    i = j = 0\n"
    "    while i < len(left) and j < len(right):\n",
    "Question: A train leaves at 3 pm and drives 120 km at 60 km per hour. It then "
    "waits for half an hour and drives back at the same speed. When is it home "
    "again?\n"
    "Answer: Let's think step by step.",
    "To bake bread you need flour, water, salt and yeast. First, mix the flour and "
    "the salt in a large bowl. Then stir the yeast into warm water and wait until it "
    "foams. After that,",
    "Attention lets every word in a text look at all the words before it. A "
    "recurrent memory works in a different way: it reads the words one by one and",
]


FIRST = (  # comes before every text, so that it fills a few chunks
    "The town had a market every Tuesday. Farmers came before sunrise with carts of apples, onions "
    "and cheese, and by noon most of it was gone. The baker kept a list of who owed what, written "
    "in pencil on the back of an old map. Nobody had ever seen him rub out a name. In the winter "
    "the square was empty except for the fountain, which froze from the edges inward, so that "
    "children could guess the date from the size of the hole in the ice. An engineer from the "
    "railway once measured it for a month. She drew a curve, compared it with the thermometer at "
    "the station, and found that the fountain was right more often than the forecast. The mayor "
    "had her drawing framed. It hung in the hall between a stuffed owl and a clock that ran four "
    "minutes fast, and visitors were always told about all three."
)


def same_text(path, chunk, passes, count=64):
    """Read a few texts with the real weights, and write on, in plain tinygrad and with passes.

    Plain tinygrad reads at most 16 tokens at once, because larger chunks take too long to compile.
    Another text comes before each one, so that it's long enough, and for large chunks all of them.
    """
    from tinygrad.llm.tokenizer import SimpleTokenizer

    model, about = real(path)
    words = SimpleTokenizer.from_gguf_kv(about)
    found, code, texts = {}, {}, [f"{FIRST}\n\n{text}" for text in TEXTS]
    if chunk > CHUNKS[0]:
        around = [TEXTS[i + 1 :] + TEXTS[: i + 1] for i in range(len(TEXTS))]
        texts = ["\n\n".join([FIRST, *x]) for x in around]
    for version, used in (("plain", []), ("ours", passes)):
        reader = Reader(model, chunk if used else min(chunk, CHUNKS[0]))
        with compiler.use(used, strict=True):
            for i, text in enumerate(texts):
                tokens = words.encode(text)
                left = len(tokens) % chunk  # there should be some, for the smaller chunks
                assert len(tokens) > 2 * chunk and left, f"{len(tokens)} tokens don't fit {chunk}"
                first = reader.read(tokens)
                found[version, i] = [first, *reader.write(first, len(tokens), count - 1)]
            long = words.encode("\n\n".join(TEXTS * 9))[:PROMPT]
            assert len(long) == PROMPT
            read, write = clock(reader, long)
            speed = f"reads {PROMPT / read * 1000:.0f} and writes {ANSWER / write * 1000:.1f}"
            print(f"{version}, {reader.chunk} at once: {speed} tokens per second", flush=True)
        code[version] = [fingerprint(reader.readers[reader.chunk]), fingerprint(reader.write_one)]
    same = 0
    for i, text in enumerate(TEXTS):
        plain, ours = found["plain", i], found["ours", i]
        alike = next((n for n in range(count) if plain[n] != ours[n]), count)
        same += alike == count
        print(f"...{text[-160:]!r}\n  plain: {words.decode(plain)!r}")
        print("  ours:  the same" if alike == count else f"  ours:  {words.decode(ours)!r}")
        if alike < count:
            print(f"  The first {alike} of {count} tokens are the same.")
    print(f"{same} of {len(TEXTS)} texts are the same, {count} tokens each, read {chunk} at once.")
    if chunk > CHUNKS[0]:
        print(f"Plain tinygrad read them {CHUNKS[0]} at once.")
    changed = [n for n, a, b in zip(("reading", "writing"), *code.values(), strict=True) if a != b]
    print(f"Our passes changed the code for: {', '.join(changed) or 'nothing'}.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--passes", type=Path, default=compiler.HERE / "passes")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--chunk", type=int, help="only this size, in this process")
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[], help="with --chunk: also these"
    )
    parser.add_argument("--weights", type=Path, help="a .gguf file, to compare the text it writes")
    parser.add_argument("--speed", action="store_true", help="with --weights: only time it")
    parser.add_argument("--wait", action="store_true", help="with --chunk: time it when told to")
    a = parser.parse_args()
    passes = None if a.plain else a.passes
    if a.weights and not a.speed:
        return same_text(a.weights, a.chunk or 16, compiler.saved(passes) if passes else [])
    if a.chunk:
        with contextlib.suppress(KeyboardInterrupt):
            loaded = compiler.saved(passes) if passes else []
            one_size(a.model, a.chunk, loaded, a.lengths, a.weights, a.wait)
        return
    sizes = every_size(os.environ["DEV"], a.model, passes, [1, *CHUNKS])
    print(show_sizes(sizes))
    if fastest := best(sizes):
        print(f"Writing: {ANSWER * 1000 / fastest['write']:.0f} tokens per second")


if __name__ == "__main__":
    main()
