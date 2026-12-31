"""A whole language model on an Intel NPU, one step at a time. Early: right answers, then speed.

    python npu_lm.py tiny                                a very small model with random weights
    python npu_lm.py tiny --device CPU                   the same in OpenVINO, on another device
    python npu_lm.py qwen3.5-0.8b --weights <file.gguf>

tinygrad writes into the model's memories in place. An NPU program can't: it only takes inputs and
returns answers. So one step becomes a function of the tokens, the position and the memories, and it
returns the scores and the new memories, which go back in with the next step (npu.without_stores).

An NPU also wants every size to be known. So softmax attention looks at its whole table of keys and
values, with a mask for what isn't filled. tinygrad does that itself for models that only look back
a limited distance. Here that distance is the whole context.
"""

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np
import tinygrad.llm.model as llm
from tinygrad import Tensor, dtypes, nn
from tinygrad.llm.tokenizer import SimpleTokenizer
from tinygrad.uop.ops import Ops, UOp

import compiler
import models
import npu

MEMORIES = ("cache_kv", "conv_state", "recurrent_state")


@contextlib.contextmanager
def one_graph():
    """Without tinygrad's own function calls around every layer."""
    before, llm.function = llm.function, lambda **_: lambda fn: fn
    try:
        yield
    finally:
        llm.function = before


def fixed_sizes(model, chunk):
    """Give the model memories that are looked at as a whole. Returns {name: memory}."""
    found, context = {}, model.max_context
    for i, block in enumerate(model.blk):
        object.__setattr__(block.config, "sliding_window", context)
        if hasattr(block, "cache_kv"):
            two, batch, heads, _, size = block.cache_kv.shape
            block.ring = -(-(context + chunk) // 64) * 64
            block.cache_kv = Tensor.zeros(two, batch, heads, block.ring, size, dtype=dtypes.half)
            block.freqs_cis = block.freqs_cis.contiguous().realize()
        for name in MEMORIES:
            if hasattr(block, name):
                memory = Tensor.zeros(*getattr(block, name).shape, dtype=getattr(block, name).dtype)
                setattr(block, name, memory.contiguous().realize())
                found[f"{i}.{name}"] = getattr(block, name)
    return found


def translated(answer, inputs, memories, weights, passes=(), used=None):
    """(steps, answers) for one part of the model. Its answers: `answer`, then the new memories."""
    graph = UOp.sink(answer.float().uop)
    for p in passes:
        if "NPU" in p.CHIPS:
            new = compiler.attempt(p, "graph", (graph,), True)
            graph = graph if new is None else new
            graph = graph if new is None else new
    kept = [npu.memory_of(m.uop) for m in memories]
    graph, after = npu.without_stores(graph, kept)
    both = npu.sizes_in_16_bits(UOp.sink(*graph.src, *after))  # in one go, as they share a lot
    used = both.toposort()
    position = next((u for u in used if u.op is Ops.PARAM), UOp.variable("start_pos", 0, 1))
    weights = {k: u for k, u in weights.items() if npu.memory_of(u) in used}
    translation = npu.Translation([*(x.uop for x in inputs), position, *kept], weights)
    outs = [translation.full(both.src[0])]
    for memory, new in zip(kept, both.src[1:], strict=True):
        new = new if new.dtype is memory.dtype else new.cast(memory.dtype)
        outs.append(translation.full(new))
    return translation.steps, outs


def translated_layer(model, i, memories, weights, count, passes=(), used=None):
    """Layer i for `count` tokens. Inputs: the numbers from the layer before, the position and this
    layer's memories."""
    size = model.token_embd.weight.shape[1]
    x = Tensor.zeros(1, count, size).contiguous().realize()
    tokens = Tensor.zeros(1, count, dtype=dtypes.int32)
    at = UOp.variable("start_pos", 0, model.max_context - 1).bind(0)
    with one_graph():
        answer, *_ = model.blk[i](x, (at,), None, tokens, None)
    return translated(answer, [x], memories, weights, passes, used)


def one_layer(name, count, seed=0):
    """The first layer of a model with random weights, as a program for the loop to work on: it
    reads `count` tokens. Returns (a function from passes to steps, its inputs, its
    weights)."""
    model = models.build(name, context=256, num_blocks=1, vocab_size=256)
    memories, weights = list(fixed_sizes(model, count).values()), weights_of(model)
    rng, size = np.random.default_rng([seed, 1]), model.token_embd.weight.shape[1]
    given = [rng.normal(size=(1, count, size)).astype("f4"), np.array(0, "i4")]
    given += [rng.normal(size=m.shape).astype(m.numpy().dtype).ravel() for m in memories]

    def job(passes=(), used=None):
        return translated_layer(model, 0, memories, weights, count, passes, used)

    return job, given, {k: Tensor(u).numpy() for k, u in weights.items()}


def weights_of(model):
    found = {}
    for name, p in nn.state.get_state_dict(model).items():
        if not name.endswith(MEMORIES) and p.uop not in found.values():
            found[name] = p.uop
    return found


class OnNPU:
    """Reads tokens in chunks of one size and then one at a time, and keeps the memories.

    Every layer is a program of its own. As one program, Qwen3.5-0.8B needed more memory to compile
    than a laptop with 48 GB had left. Looking up the tokens' vectors happens outside the NPU."""

    def __init__(self, model, runner, chunk, passes=()):
        self.runner, self.chunk = runner, chunk
        memories, weights = fixed_sizes(model, chunk), weights_of(model)
        runner.keep({k: Tensor(u).numpy() for k, u in weights.items()})
        self.vectors = model.token_embd.weight.float().numpy()
        self.layers = [
            [m for name, m in memories.items() if name.startswith(f"{i}.")]
            for i in range(len(model.blk))
        ]
        self.jobs = {
            (n, i): translated_layer(model, i, kept, weights, n, passes)
            for n in {chunk, 1}
            for i, kept in enumerate(self.layers)
        }
        x = Tensor.zeros(1, 1, self.vectors.shape[1]).contiguous().realize()
        scores = model.output(model.output_norm(x))
        self.jobs["scores"] = translated(scores, [x], [], weights, passes)
        self.start()

    def start(self):
        self.state = [[m.numpy().ravel() * 0 for m in kept] for kept in self.layers]
        self.at = 0

    def run(self, name, given):
        return self.runner(*self.jobs[name], given, name=str(name))[0]

    def read(self, tokens):
        """The scores of every possible next token."""
        while tokens:
            count = self.chunk if len(tokens) >= self.chunk else 1
            x, at = self.vectors[tokens[:count]][None], np.array(self.at, "i4")
            for i, state in enumerate(self.state):
                x, *self.state[i] = self.run((count, i), [x, at, *state])
            tokens, self.at = tokens[count:], self.at + count
        return self.run("scores", [x[:, -1:], at])[0][0, -1]

    def on_chip(self, count, calls=20):
        """ms for one step of `count` tokens: only the programs, not the files in between."""
        x, at = self.vectors[[0] * count][None], np.array(self.at, "i4")
        jobs = [((count, i), [x, at, *state]) for i, state in enumerate(self.state)]
        jobs.append(("scores", [x[:, -1:], at]))
        return sum(self.runner(*self.jobs[k], given, calls, name=str(k))[1] for k, given in jobs)


def read_text(model, tokens, a):
    """How well both predict each next token of a real text, one token at a time."""
    right = []
    for at, token in enumerate(tokens[:-1]):
        right.append(models.logits(model, Tensor([[token]], dtype=dtypes.int32), at).numpy()[0, -1])
    runner = npu.Runner(a.device)
    ours = OnNPU(model, runner, 1, compiler.saved() if a.passes else ())
    found = [ours.read([token]) for token in tokens[:-1]]
    runner.close()
    right, found, after = np.stack(right), np.stack(found), np.array(tokens[1:])

    def loss(scores):
        scores = scores.astype("f8") - scores.max(-1, keepdims=True)
        chances = scores - np.log(np.exp(scores).sum(-1, keepdims=True))
        return -chances[np.arange(len(after)), after].mean()

    same = (right.argmax(-1) == found.argmax(-1)).sum()
    off = [npu.typical(f - r) / npu.typical(r) for f, r in zip(found, right, strict=True)]
    print(f"{len(after)} tokens. Same likeliest next token: {same}.")
    print(f"Loss: tinygrad {loss(right):.4f}, here {loss(found):.4f}.")
    print(f"Typical error of the scores: median {np.median(off):.2%}, at worst {max(off):.2%}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", choices=list(models.MODELS))
    parser.add_argument("--device", default="NPU")
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--weights", type=Path, help="a .gguf file, instead of random numbers")
    parser.add_argument("--text", type=int, metavar="N", help="with --weights: predict N tokens")
    parser.add_argument("--passes", action="store_true", help="use the passes for the NPU")
    a = parser.parse_args()
    if a.weights:
        model, about = models.real(a.weights, a.context)
        words = SimpleTokenizer.from_gguf_kv(about)
        tokens = words.encode("\n\n".join(models.TEXTS))[: 3 * a.chunk + 3]
    else:
        model = models.build(a.model, context=a.context)
        tokens = models.prompt(3 * a.chunk + 3, model.config.vocab_size)
    if a.text:
        tokens = words.encode("\n\n".join(models.TEXTS))[: a.text + 1]
        return read_text(model, tokens, a)
    ends = [a.chunk, 2 * a.chunk, 3 * a.chunk, 3 * a.chunk + 1, 3 * a.chunk + 3]
    right, at = [], 0
    for end in ends:
        while at < end:
            count = a.chunk if end - at >= a.chunk else 1
            some = Tensor([tokens[at : at + count]], dtype=dtypes.int32)
            scores, at = models.logits(model, some, at).numpy()[0, -1], at + count
        right.append(scores)
    runner = npu.Runner(a.device)
    begin = time.time()
    ours = OnNPU(model, runner, a.chunk, compiler.saved() if a.passes else ())
    steps = sum(len(job[0]) for job in ours.jobs.values())
    print(
        f"{len(ours.jobs)} programs, {steps} operations, translated in {time.time() - begin:.1f} s"
    )
    at = 0
    for end, exact in zip(ends, right, strict=True):
        begin = time.time()
        found, at = ours.read(tokens[at:end]), end
        off = npu.typical(found - exact) / npu.typical(exact)
        same = found.argmax() == exact.argmax()
        print(f"{end} tokens: typical error {off:.2%}, same next token: {same}", end="")
        print(f", {time.time() - begin:.1f} s")
    for count in (a.chunk, 1):
        print(f"The NPU's own time for a step of {count} tokens: {ours.on_chip(count):.1f} ms")
    runner.close()


if __name__ == "__main__":
    main()
