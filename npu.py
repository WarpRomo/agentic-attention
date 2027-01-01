"""Run attention on an Intel NPU, by handing tinygrad's graph to Intel's own compiler (OpenVINO).

    python npu.py                      check and time the practice programs that fit
    python npu.py gated-deltanet-16    only these
    python npu.py --device CPU         the same through OpenVINO, on another device
    python npu.py --check              everything in checks.py that can be translated

An NPU runs whole matrix multiplies, not kernels with loops and lanes. So here tinygrad only makes
the graph, and of our passes only the `graph` function is used. translate() turns the graph into a
list of OpenVINO operations. npu_runner.py builds and runs it, and needs only OpenVINO and
NumPy, because it may have to run elsewhere: WSL can't see the NPU, so there it runs in Python on
Windows. Set NPU_PYTHON to that Python, for example /mnt/c/openvino/Scripts/python.exe.
"""

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import GroupOp, Ops, UOp

import compiler
import programs
from judging import typical

HERE = Path(__file__).resolve().parent
TYPES = {dtypes.half: "f16", dtypes.float: "f32", dtypes.bool: "boolean", dtypes.int: "i32"}
TYPES[dtypes.weakint] = "i32"
FLOATS = (dtypes.half, dtypes.float)
SAME = {Ops.STAGE, Ops.DETACH, Ops.CONTIGUOUS_BACKWARD}  # these change nothing about the numbers
ONE_TO_ONE = {
    Ops.ADD: "add",
    Ops.SUB: "subtract",
    Ops.MUL: "multiply",
    Ops.MAX: "maximum",
    Ops.CMPLT: "less",
    Ops.CMPEQ: "equal",
    Ops.CMPNE: "not_equal",
    Ops.AND: "logical_and",
    Ops.OR: "logical_or",
    Ops.XOR: "logical_xor",
    Ops.WHERE: "select",
    Ops.SQRT: "sqrt",
    Ops.SIN: "sin",
    Ops.NEG: "negative",
    Ops.MOD: "floor_mod",
}
FOR_BOOLS = {Ops.AND, Ops.OR, Ops.XOR}
SAME_FOR_BOOLS = {Ops.MUL: Ops.AND, Ops.ADD: Ops.OR, Ops.MAX: Ops.OR}


# ---- from tinygrad's graph to a list of operations


class Translation:
    """steps is the list. Every step is [operation, numbers of the steps it reads, more arguments].

    A value that repeats along a dimension is kept once, with size 1 there, because OpenVINO repeats
    it by itself. That also shows which sums of products are matrix multiplies. `held` is the size
    a value really has, next to the shape that tinygrad thinks it has.
    """

    def __init__(self, inputs, weights=None):
        """weights: {name: node} of numbers that never change. The runner reads them from a file."""
        self.steps, self.known, self.whole = [], {}, {}
        named = [("weight", [name], u) for name, u in (weights or {}).items()]
        for name, more, u in [("parameter", [], u) for u in inputs] + named:
            self.known[u] = self.add(name, [], [*more, list(u.shape), TYPES[u.dtype]]), u.shape
            # An input is often memory with a shape on top. A pass may read the memory itself.
            memory = u
            while memory.op is Ops.RESHAPE:
                memory = memory.src[0]
                self.whole[memory] = u

    def add(self, name, reads, more=()):
        self.steps.append([name, reads, list(more)])
        return len(self.steps) - 1

    def constant(self, value, dtype):
        """Numbers in the code can have a weak type, which adapts to others. Use 32 bits then."""
        return self.add("constant", [], [value, TYPES.get(dtype, "f32")])

    def reshape(self, at, old, new):
        return at if tuple(old) == tuple(new) else self.add("reshape", [at], [list(new), False])

    def permute(self, at, order):
        same = list(order) == list(range(len(order)))
        return at if same else self.add("transpose", [at], [list(order)])

    def full(self, u):
        """The value with nothing left out."""
        at, held = self.value(u)
        return at if held == u.shape else self.add("broadcast", [at], [list(u.shape)])

    def value(self, u):
        """(number of the step, held) for a node of tinygrad's graph."""
        for x in u.toposort(gate=lambda x: x not in self.known):  # no deep recursion
            if x not in self.known and x._shape is not None and not is_only_a_shape(x):
                self.known[x] = self.work_out(x)
        return self.known[u]

    def work_out(self, u):
        if u in self.whole:
            at, shape = self.known[self.whole[u]]
            return self.reshape(at, shape, u.shape), u.shape
        if u.op in SAME:
            return self.known[u.src[0]]
        if u.op is Ops.CONST:
            return None, ()  # its type depends on who uses it
        if u.op is Ops.CAST:
            return self.typed(u.src[0], u.dtype), self.known[u.src[0]][1]
        if u.op in GroupOp.Movement:
            return self.move(u)
        if u.op is Ops.NATIVE:
            return self.native(u)
        if u.op is Ops.REDUCE:
            return self.reduce(u)
        if u.op is Ops.STACK:
            return self.stack(u)
        if u.op in (Ops.RECIP, Ops.EXP2, Ops.LOG2):
            at, held = self.typed(u.src[0], u.dtype), self.known[u.src[0]][1]
            if u.op is Ops.RECIP:
                return self.together("divide", [self.constant(1, u.dtype), at], [(), held])
            by = self.constant(math.log(2), u.dtype)
            if u.op is Ops.EXP2:
                at, held = self.together("multiply", [at, by], [held, ()])
                return self.together("exp", [at], [held])
            at, held = self.together("log", [at], [held])
            return self.together("divide", [at, by], [held, ()])
        if u.op in ONE_TO_ONE and (u.op not in FOR_BOOLS or u.dtype is dtypes.bool):
            return self.elementwise(u)
        raise NotImplementedError(f"{u.op} with {u.dtype} isn't translated for the NPU yet")

    def native(self, u):
        """An OpenVINO operation that a pass asks for by name, if tinygrad has nothing like it:

            UOp(Ops.NATIVE, src=(like, *reads), arg=(name, *more))

        becomes opset13.<name>(*reads, *more). The answer has the shape and type of `like`, which
        isn't used for anything else. For example, arg=("softmax", 2) with x as both sources."""
        name, *more = u.arg
        reads = [self.typed(s, u.dtype) if s.op is Ops.CONST else self.full(s) for s in u.src[1:]]
        return self.add(name, reads, more), u.shape

    def typed(self, u, dtype):
        """The value as this type."""
        dtype = dtype if dtype in TYPES else dtypes.float
        if u.op is Ops.CONST:
            return self.constant(u.arg, dtype)
        at = self.known[u][0]
        return at if u.dtype is dtype else self.add("convert", [at], [TYPES[dtype]])

    def elementwise(self, u):
        types = [s.dtype for s in u.src if s.op is not Ops.CONST and s.dtype is not dtypes.bool]
        dtype = next((d for d in [*types, u.dtype] if d in TYPES), dtypes.float)
        want = [dtype] * len(u.src)
        if u.op is Ops.WHERE:
            want = [dtypes.bool, u.dtype, u.dtype]
        elif u.op in FOR_BOOLS:
            want = [dtypes.bool] * 2
        op = SAME_FOR_BOOLS.get(u.op, u.op) if u.dtype is dtypes.bool else u.op
        reads = [self.typed(*x) for x in zip(u.src, want, strict=True)]
        return self.together(ONE_TO_ONE[op], reads, [self.known[s][1] for s in u.src])

    def together(self, name, reads, shapes):
        """An operation on every number, with as few dimensions as possible.

        Neighbouring dimensions are merged if they repeat in the same values. Intel's compiler
        (2026.5.1) can mix up the first two otherwise: it gives wrong answers for exp(x * 0.7) + 1
        of size (2, 2, 16), but not of size (4, 16).

        Rows stay apart if every value has them or is a single number, so that the NPU can cut the
        work up. Without that, exp(x * 0.7) + 1 is wrong again, and so is the sum of two halves of
        a table that were each multiplied by their own rows. If a value only repeats along the
        rows, keeping them made Gated DeltaNet 2x slower.
        """
        held = np.broadcast_shapes(*shapes)
        shapes = [(1,) * (len(held) - len(s)) + tuple(s) for s in shapes]
        groups = []
        for i in (i for i, size in enumerate(held) if size > 1):
            repeats = [s[i] == 1 for s in shapes]
            if groups and groups[-1][0] == repeats:
                groups[-1][1].append(i)
            else:
                groups.append((repeats, [i]))
        rows = groups and (len(groups) == 1 or not any(groups[-1][0]))
        if rows and len(axes := groups[-1][1]) > 1:
            groups[-1:] = [(None, axes[:-1]), (None, axes[-1:])]
        small = lambda s: [math.prod(s[i] for i in axes) for _, axes in groups]  # noqa: E731
        reads = [self.reshape(at, s, small(s)) for at, s in zip(reads, shapes, strict=True)]
        return self.reshape(self.add(name, reads), small(held), held), held

    def stack(self, u):
        """Values next to each other, along a new first dimension."""
        held = np.broadcast_shapes(*(self.known[s][1] for s in u.src))
        parts = []
        for s in u.src:
            at = self.typed(s, u.dtype)
            if self.known[s][1] != held:
                at = self.add("broadcast", [at], [list(held)])
            parts.append(self.reshape(at, held, (1, *held)))
        return self.add("concat", parts), (len(parts), *held)

    def move(self, u):
        source = u.src[0]
        at, held = self.known[source]
        if at is None:
            at = self.constant(source.arg, u.dtype)
        if u.op is Ops.EXPAND:  # new dimensions in front
            new = (1,) * len(u.marg) + held
            return self.reshape(at, held, new), new
        if u.op is Ops.PERMUTE:
            return self.permute(at, u.marg), tuple(held[i] for i in u.marg)
        if u.op is Ops.RESHAPE:
            new = reshaped(source.shape, held, u.shape)
            if new is None:
                at, held, new = self.full(source), source.shape, u.shape
            return self.reshape(at, held, new), new
        if u.op is Ops.SHRINK:
            cut = [i for i, (_, size) in enumerate(u.marg) if held[i] != size and held[i] > 1]
            new = tuple(1 if h == 1 else size for h, (_, size) in zip(held, u.marg, strict=True))
            if not cut:
                return at, new
            begin = [u.marg[i][0] for i in cut]
            end = [u.marg[i][0] + u.marg[i][1] for i in cut]
            return self.add("slice", [at], [begin, end, [1] * len(cut), cut]), new
        at = self.full(source)
        before = [begin for begin, _ in u.marg]
        after = [size - b - s for (b, size), s in zip(u.marg, source.shape, strict=True)]
        if u.dtype is dtypes.bool:  # OpenVINO doesn't pad these
            at = self.add("pad", [self.add("convert", [at], ["i32"])], [before, after, "constant"])
            return self.add("convert", [at], ["boolean"]), u.shape
        return self.add("pad", [at], [before, after, "constant"]), u.shape

    # ---- sums

    def reduce(self, u):
        """A sum or maximum over the first dimensions, which disappear."""
        kind, count = u.arg
        source = u.src[0]
        axes = list(range(len(source.shape)))
        while source.op is Ops.PERMUTE or is_only_rounding(source):  # look at the numbers before
            if source.op is Ops.PERMUTE:
                axes = [source.marg[i] for i in axes]
            source = source.src[0]
        summed, kept = axes[:count], axes[count:]
        if kind is Ops.ADD and source.op is Ops.MUL and u.dtype in FLOATS:
            if (found := self.multiply_tables(source, summed, kept, u.dtype)) is not None:
                return found
        name = {Ops.ADD: "reduce_sum", Ops.MAX: "reduce_max"}.get(kind)
        if name is None:
            raise NotImplementedError(f"reducing with {kind} isn't translated for the NPU yet")
        at, held = self.typed(source, u.dtype), self.known[source][1]
        # As few dimensions as possible, for the same reason as in `together`. The sum stays where
        # it is, because a transpose just before it also gave wrong answers.
        groups = [(k, list(g)) for k, g in itertools.groupby(range(len(held)), summed.__contains__)]
        at = self.reshape(at, held, [math.prod(held[i] for i in g) for _, g in groups])
        at = self.add(name, [at], [[i for i, (k, _) in enumerate(groups) if k], False])
        left, order = (
            [i for i in range(len(held)) if i in kept],
            [sorted(kept).index(i) for i in kept],
        )
        now = [math.prod(held[i] for i in g) for k, g in groups if not k]
        at = self.permute(self.reshape(at, now, [held[i] for i in left]), order)
        held, times = (
            tuple(held[i] for i in kept),
            math.prod(source.shape[i] for i in summed if held[i] == 1),
        )
        if kind is Ops.ADD and times > 1:  # a repeated value was only added once
            return self.together("multiply", [at, self.constant(times, u.dtype)], [held, ()])
        return at, held

    def multiply_tables(self, product, summed, kept, dtype):
        """sum(a * b) over some dimensions as a matrix multiply. None if it isn't one.

        The answer has the dimensions in `kept`, in that order.
        """
        shape = product.shape
        factors = [
            (f, (1,) * (len(shape) - len(self.known[f][1])) + self.known[f][1])
            for f in split(product)
        ]
        inside = [f for f in factors if any(f[1][i] > 1 for i in summed)]
        # What doesn't change along the sum goes outside: (a @ b) * scale. It's less work, and
        # Intel's compiler (2026.5.1) gives wrong answers for some tables that are scaled first.
        outside = [f for f in factors if f not in inside]
        if len(inside) != 2:
            return None
        (a, in_a), (b, in_b) = inside
        both = [i for i in range(len(shape)) if in_a[i] > 1 and in_b[i] > 1]
        joined = [i for i in both if i in summed]
        if not joined or any(shape[i] > 1 and i not in both for i in summed):
            return None
        batch = [i for i in kept if i in both or in_a[i] == in_b[i] == 1]
        rows = [i for i in kept if in_a[i] > 1 and i not in both]
        columns = [i for i in kept if in_b[i] > 1 and i not in both]
        flat = {i: (in_a[i] if in_a[i] > 1 else in_b[i]) for i in range(len(shape))}
        size = lambda axes: math.prod(flat[i] for i in axes)  # noqa: E731
        lead = [size(batch)]  # one batch dimension

        def side(f, held, first, second):
            order = batch + first + second
            order += [i for i in range(len(shape)) if i not in order]  # all of size 1
            at = self.reshape(self.typed(f, dtype), self.known[f][1], held)
            at, now = self.permute(at, order), [held[i] for i in order]
            return self.reshape(at, now, [*lead, size(first), size(second)])

        at = self.add(
            "matmul", [side(a, in_a, rows, joined), side(b, in_b, joined, columns)], [False, False]
        )
        order = batch + rows + columns
        at = self.reshape(at, [*lead, size(rows), size(columns)], [flat[i] for i in order])
        at = self.permute(at, [order.index(i) for i in kept])
        held = tuple(flat[i] for i in kept)
        for f, h in outside:
            scale = self.reshape(self.typed(f, dtype), self.known[f][1], h)
            scale, h = self.permute(scale, [*summed, *kept]), [h[i] for i in kept]
            scale = self.reshape(scale, [1] * len(summed) + h, h)
            at, held = self.together("multiply", [at, scale], [held, tuple(h)])
        return at, held


def is_only_a_shape(u):
    whole = all(s.op is Ops.CONST for s in u.src)  # else it holds a position
    return u.op is Ops.STACK and u.dtype in (dtypes.weakint, dtypes.void) and whole


def is_only_rounding(u):
    return u.op is Ops.CAST and {u.dtype, u.src[0].dtype} <= set(FLOATS)


def memory_of(u):
    """The memory that this is a view of."""
    while u.op in GroupOp.Movement or u.op is Ops.AFTER:
        u = u.src[0]
    return u


def seen_through(view, memory):
    """The same view, of other numbers."""
    if view.op not in GroupOp.Movement and view.op is not Ops.AFTER:
        return memory
    inner = seen_through(view.src[0], memory)
    return inner if view.op is Ops.AFTER else view.replace(src=(inner, *view.src[1:]))


def after_writing(view, value, memory):
    """What is in the memory after `value` was written into this view of it."""
    if view.op is Ops.AFTER:
        return after_writing(view.src[0], value, memory)
    if view.op is Ops.RESHAPE:
        return after_writing(view.src[0], value.reshape(view.src[0].shape), memory)
    if view.op is Ops.PERMUTE:
        back = tuple(sorted(range(len(view.marg)), key=view.marg.__getitem__))
        return after_writing(view.src[0], value.permute(back), memory)
    if view.op is not Ops.SHRINK:
        if view.op in GroupOp.Movement:
            raise NotImplementedError(f"writing through {view.op} isn't translated for the NPU yet")
        return value
    whole = view.src[0].shape
    inside = None
    for i, (begin, size) in enumerate(view.marg):
        if size == whole[i]:
            continue
        if size != 1:
            raise NotImplementedError("writing a part of a memory isn't translated for the NPU yet")
        shape = [whole[i] if j == i else 1 for j in range(len(whole))]
        here = Tensor.arange(whole[i]).reshape(shape) == Tensor(begin)
        inside = here if inside is None else inside & here
    if inside is not None:
        old = Tensor(seen_through(view.src[0], memory))
        value = inside.where(Tensor(value).expand(whole), old).uop
    return after_writing(view.src[0], value, memory)


def without_stores(graph, memories=()):
    """The same graph as a plain function, which writes nothing: reading a memory after a write
    becomes reading the new numbers. Also returns what is in each of `memories` at the end.

    Slices that start at a variable become lookups, because an NPU wants to know every size."""
    new, now = {}, {}
    for u in graph.toposort():
        same = u.replace(src=src) if (src := tuple(new[s] for s in u.src)) != u.src else u
        if u.op is Ops.STORE:
            memory = memory_of(u.src[0])
            now[memory] = after_writing(u.src[0], src[1], now.get(memory, memory))
        elif u.op is Ops.AFTER:
            memory = memory_of(u.src[0])
            written = any(d.op is Ops.STORE and memory_of(d.src[0]) is memory for d in u.src[1:])
            same = seen_through(u.src[0], now[memory]) if written else src[0]
        elif u.op is Ops.SHRINK and any(isinstance(begin, UOp) for begin, _ in u.marg):
            same = looked_up(src[0], u.marg)
        new[u] = same
    return new[graph], [now.get(m, m) for m in memories]


def sizes_in_16_bits(graph):
    """Keep the size of a row, sqrt(mean(x * x) + tiny), within what 16 bits can hold.

    The NPU works in 16 bits. There the square of anything under 0.0002 is 0, and over 255 it is
    infinity. Then a model divides by 0, or its numbers vanish. So first divide the row by its
    largest number, and multiply the result by it again."""
    new = {}
    for u in graph.toposort():
        if u.op is not Ops.SQRT or u.src[0].op is not Ops.ADD:
            continue
        mean, tiny = u.src[0].src
        path = [mean]
        while path[-1].op in (Ops.MUL, Ops.RESHAPE, Ops.REDUCE, Ops.PERMUTE) and len(path) < 5:
            path.append(path[-1].src[0])
        kinds = [Ops.MUL, Ops.RESHAPE, Ops.REDUCE, Ops.PERMUTE, Ops.MUL]
        if [x.op for x in path] != kinds or path[2].arg[0] is not Ops.ADD:
            continue
        row, same = path[4].src
        rows_only = path[3].marg[0] == len(row.shape) - 1 and u.shape == (*row.shape[:-1], 1)
        average = mean.src[1].op is Ops.RECIP and mean.src[1].src[0].op is Ops.CONST
        if row is not same or tiny.op is not Ops.CONST or not rows_only or not average:
            continue
        if mean.src[1].src[0].arg != row.shape[-1]:
            continue
        x, least = Tensor(row), tiny.arg**0.5
        top = x.abs().max(-1, keepdim=True).maximum(least)
        # contiguous: else multiply_tables divides after the sum, and x * x is too small again.
        small, least = (x / top).contiguous(), least / top
        average = (small * small).mean(-1, keepdim=True)
        new[u] = (top * (average + least * least).sqrt()).uop
    return graph.substitute(new) if new else graph


def looked_up(source, cuts):
    for axis, (begin, size) in enumerate(cuts):
        if isinstance(begin, UOp):
            places = (Tensor.arange(size) + Tensor(begin)).cast(dtypes.int).uop
            like = source.shrink(
                tuple((0, size if i == axis else s) for i, s in enumerate(source.shape))
            )
            source = UOp(Ops.NATIVE, src=(like, source, places), arg=("gather", axis))
        elif size != source.shape[axis]:
            cut = [(begin, begin + size) if i == axis else None for i in range(len(cuts))]
            source = Tensor(source).shrink(tuple(cut)).uop
    return source


def split(product):
    """The factors of a product."""
    return [f for s in product.src for f in (split(s) if s.op is Ops.MUL else [s])]


def reshaped(old, held, new):
    """A reshape of a value that is kept once where it repeats. None if it can't stay so."""
    if tuple(held) == tuple(old):
        return tuple(new)
    result, i, j = [], 0, 0
    while i < len(old) or j < len(new):  # the smallest groups of dimensions that match
        first_i, first_j, a, b = i, j, 1, 1
        while True:
            if a <= b and i < len(old) and (a < b or i == first_i):
                a, i = a * old[i], i + 1
            elif j < len(new) and (b < a or j == first_j):
                b, j = b * new[j], j + 1
            else:
                break
        group = held[first_i:i]
        if math.prod(group) == math.prod(old[first_i:i]):
            result += new[first_j:j]
        elif math.prod(group) == 1:
            result += [1] * (j - first_j)
        else:
            return None
    return tuple(result)


def translate(fn, args, passes=(), used=None):
    """The steps for fn(*args), and which of them are its answers. The names of the passes that
    changed something go into the list `used`."""
    out = fn(*args)
    outs = out if isinstance(out, tuple) else (out,)
    graph = UOp.sink(*(t.uop for t in outs))
    for p in passes:
        if "NPU" in p.CHIPS and (new := compiler.attempt(p, "graph", (graph,), True)) is not None:
            graph = new
            if used is not None:
                used.append(p.__name__)
    graph = sizes_in_16_bits(without_stores(graph)[0])
    t = Translation([a.uop for a in args])
    return t.steps, [t.full(u) for u in graph.src]


# ---- running it


class Runner:
    """npu_runner.py in its own process. It keeps running, because starting it takes seconds."""

    def __init__(self, device="NPU", python=None):
        python = python or os.environ.get("NPU_PYTHON", sys.executable)
        self.folder = tempfile.TemporaryDirectory(dir=shared_folder(python), prefix="npu-")
        self.path, self.on_windows = Path(self.folder.name), str(python).endswith(".exe")
        self.seen_folder, self.sent = self.seen(self.path), set()
        command = [python, self.seen(HERE / "npu_runner.py"), device]
        pipes = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.process = subprocess.Popen(command, **pipes)

    def seen(self, path):
        """A path the way the runner's Python writes it."""
        if not self.on_windows:
            return str(path)
        command = ["wslpath", "-w", str(path)]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    def keep(self, weights):
        """Numbers that never change, for the steps called `weight`."""
        np.savez(self.path / "weights.npz", **weights)

    def __call__(self, steps, outs, args, calls=0, profile=False, name=None):
        """Returns (answers, ms per call). It only times with calls > 0. After a call with
        profile=True, `operations` has the time of every operation. A program with a name is sent
        once and then stays ready."""
        np.savez(self.path / "in.npz", *args)
        job = dict(name=name, calls=calls, folder=self.seen_folder)
        if name is None or name not in self.sent:
            job |= dict(steps=steps, outs=outs)
            self.sent.add(name)
        job["profile"] = profile
        if (self.path / "weights.npz").exists():
            job["weights"] = self.seen(self.path / "weights.npz")
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"The NPU runner stopped, exit code {self.process.wait()}")
        found = json.loads(line)
        if "problem" in found:
            raise RuntimeError(found["problem"])
        self.operations = found.get("operations")
        with np.load(self.path / "out.npz") as file:
            return [file[k] for k in file.files], found["ms"]

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=30)
        self.folder.cleanup()


def shared_folder(python):
    """Where both sides can reach files quickly. Python on Windows can read this repo's folder."""
    if not str(python).endswith(".exe"):
        return None
    (HERE / "work").mkdir(exist_ok=True)
    return HERE / "work"


def answers(fn, args, passes, runner, calls=0):
    """What the NPU makes of fn(*args), as a row of numbers like measure.answer, and ms per call."""
    found, ms = runner(*translate(fn, args, passes), [a.numpy() for a in args], calls)
    return as_row(found), ms


def as_row(found):
    return np.concatenate([x.astype("f4").ravel() for x in found])


def tuple_of(out):
    return [t.numpy() for t in (out if isinstance(out, tuple) else (out,))]


# ---- what the loop needs


PRACTICE = {
    "normal": (programs.normal, programs.qkv(1024, 8, 64)),
    "causal": (programs.causal, programs.qkv(1024, 8, 64)),
    "linear": (programs.linear, programs.qkv(1024, 8, 64)),
    "gated-deltanet-token": (programs.gated_deltanet_token, programs.token(1, 16, 128)),
    "gated-deltanet-16": (programs.gated_deltanet, programs.recurrent(1, 16, 16, 128, 128)),
}
SOFTMAX = {
    "normal": PRACTICE["normal"],
    "causal": PRACTICE["causal"],
    "grouped-query": (programs.grouped_query, programs.qkv(1024, 8, 64, kv_heads=2)),
}
# For --family. A layer of a real model with random weights is (model, tokens it reads at once)
FAMILIES = {
    "softmax": SOFTMAX,
    "qwen-gated-deltanet": {
        "qwen-layer-16-tokens": ("qwen3.5-0.8b", 16),
        "qwen-layer-1-token": ("qwen3.5-0.8b", 1),
    },
}
LAYERS = [("tiny", 1), ("tiny", 8), ("tiny", 16), ("tiny-shared", 13), ("qwen3.5-0.8b", 16)]
EXTREME = (
    "large",
    "huge",
    "infinity",
    "nan",
    "zeros",
    "every size",
    "one large",
    "ignored",
    "one enormous",
    "overflow",
)


def program(runner, name):
    """(a function from passes to steps, its inputs, the exact answer) for a program that counts."""
    if name in PRACTICE | SOFTMAX:
        fn, shapes = (PRACTICE | SOFTMAX)[name]
        args = programs.inputs(shapes)
        exact = as_row(tuple_of(fn(*(a.float() for a in args))))
        return lambda *more: translate(fn, args, *more), [a.numpy() for a in args], exact
    family = next(x for x in FAMILIES.values() if name in x)
    return layer(runner, *family[name])


def layer(runner, *about, seed=0):
    """The same for a layer. The exact answer comes from OpenVINO on the CPU, in 32 bits."""
    import npu_lm

    job, given, weights = npu_lm.one_layer(*about, seed)
    runner.keep(weights)
    exact = Runner("CPU")
    exact.keep(weights)
    row = as_row(exact(*job(), given)[0])
    exact.close()
    return job, given, row


def measure(runner, name, versions, rounds=15, calls=5):
    """Like measure.measure: versions take turns in a new order each round. Returns {name: ms} and
    {name: speedup over the first}. A version with a wrong answer isn't timed, it raises."""
    translated, given, exact = program(runner, name)
    jobs = {name: translated(passes) for name, passes in versions.items()}
    # A layer has a rounding error of its own in 16 bits. A pass may not make it much worse.
    plain = typical(as_row(runner(*translated(), given)[0]) - exact)
    for name, job in jobs.items():
        found = as_row(runner(*job, given)[0])
        if not typical(found - exact) < max(0.01 * typical(exact), 1.2 * plain):
            raise RuntimeError(f"wrong answers from the version `{name}`")
    times = np.zeros((rounds, len(jobs)))
    for turn in times:
        for i in np.random.permutation(len(jobs)):
            turn[i] = runner(*list(jobs.values())[i], given, calls)[1]
    ms, speedup = np.median(times, axis=0), np.median(times[:, :1] / times, axis=0)
    same = [job == next(iter(jobs.values())) for job in jobs.values()]  # then it's only noise
    speedup = [1.0 if s else x for s, x in zip(same, speedup.tolist(), strict=True)]
    return dict(zip(jobs, ms.tolist(), strict=True)), dict(zip(jobs, speedup, strict=True))


def test(runner, after, before, family=None):
    """The same as improve.test, on the NPU."""
    result, counts = {}, FAMILIES[family] if family else PRACTICE
    for name in counts | PRACTICE:
        ms, faster = measure(runner, name, {"before": before, "after": after, "plain": []})
        result[name] = {k: round(v, 4) for k, v in ms.items()}
        result[name] |= dict(gain=round(faster["after"], 4), counts=name in counts)
    print("RESULT " + json.dumps(result))


ABOUT_TIMES = """(The times are shares of the real time: operations overlap on the NPU.
All steps, as npu.py translated them.)"""


def profile(runner, passes, only=None, family=None):
    """Time every operation. In the same form as loop.write_profile, so the report is the same.

    Operations overlap on the NPU, so their own times add up to far more than the program takes. So
    here each kind gets its share of the program's real time."""
    found = {}
    for name in [only] if only else FAMILIES[family] if family else PRACTICE:
        (translated, given, _), used = program(runner, name), []
        steps, outs = translated(passes, used)
        plain, ours = (runner(*x, given, 20)[1] for x in (translated(), (steps, outs)))
        plain = plain if used else ours  # the same program, so a difference is only noise
        runner(steps, outs, given, profile=True)
        code = "\n".join(
            f"{i}: {name} {reads} {more}" for i, (name, reads, more) in enumerate(steps)
        )
        kinds = {}
        for x in runner.operations:
            one = kinds.setdefault(x["kind"], dict(name=x["kind"], ms=0, count=0))
            one["ms"], one["count"] = one["ms"] + x["ms"], one["count"] + 1
        all_together = sum(one["ms"] for one in kinds.values())
        for one in kinds.values():
            one["ms"] *= ours / all_together
            one |= dict(passes=used, code=f"{ABOUT_TIMES}\n{code}")
        found[name] = dict(plain=plain, steps=list(kinds.values()))
    return found


def check_layer(runner, passes, about, seed=0, again=16):
    """What is wrong with a layer's answers with these passes, or None. How far off a layer is in 16
    bits is partly luck. So if one input fails by that alone, new ones are judged together."""
    import checks

    def draw(seed):
        translated, given, exact = layer(runner, *about, seed=seed)
        return [as_row(runner(*translated(p), given)[0]) for p in (passes, ())] + [exact]

    try:
        problem = checks.wrong(*draw(seed))
        if problem and "off by" in problem:
            rows = [draw(seed + 1 + i) for i in range(again)]
            problem = checks.wrong(*(np.concatenate(x) for x in zip(*rows, strict=True)))
    except (NotImplementedError, KeyError, RuntimeError) as failed:
        problem = str(failed)[:600]
    return problem


def whose_fault(cpu, job, given, plain, exact):
    """A wrong answer on the NPU: does the CPU get the same operations right?"""
    import checks

    try:
        problem = checks.wrong(as_row(cpu(*job, given)[0]), plain, exact)
    except RuntimeError as stopped:
        return f"OpenVINO can't run these operations on the CPU either: {str(stopped)[-200:]}"
    if problem:
        return "The CPU gets these operations wrong too, so the operations themselves are wrong."
    return (
        "OpenVINO's CPU version gets the same operations right, in 32 bits. So the formula is "
        "right, and the NPU's 16 bits or its compiler make it wrong."
    )


def check(runner, passes, randoms=40, seed=0, part=1, parts=1):
    """The checks of checks.py. The exact answer and plain tinygrad's come from the GPU, as always.

    The NPU works in 16 bits throughout, also where a program asks for 32, and doesn't keep every
    infinity and NaN. So its error may be as large as plain tinygrad's in 16 bits. What is just as
    wrong without passes isn't the fault of a pass, so it is counted on its own. A program that can
    only be translated without the passes counts as wrong.
    """
    import checks
    from measure import answer

    cpu = None  # OpenVINO on the CPU, started when something is wrong
    right, wrong, skipped, without = 0, 0, 0, {"ordinary": 0, "extreme": 0}
    for i, (name, fn, make, _) in enumerate(checks.everything(programs.SMALL, randoms, seed)):
        if i % parts != part - 1:
            continue
        args, problems = make(0), []
        given = [a.numpy() for a in args]
        try:
            jobs = [translate(fn, args)]
        except (NotImplementedError, KeyError) as problem:
            skipped += 1
            print(f"SKIP   {name}: {str(problem)[:100]}", flush=True)
            continue
        try:
            jobs.insert(0, translate(fn, args, passes))
        except (NotImplementedError, KeyError) as problem:
            wrong += 1
            print(f"WRONG  {name}: only with the passes, {str(problem)[:200]}", flush=True)
            continue
        plain, exact = (
            answer(fn, [a.cast(d).realize() if a.dtype in FLOATS else a for a in args])
            for d in FLOATS
        )
        for job in jobs[:1] if jobs[0] == jobs[1] else jobs:
            try:
                problems.append(checks.wrong(as_row(runner(*job, given)[0]), plain, exact))
            except RuntimeError as problem:
                problems.append(f"it stopped with {' '.join(str(problem).split())[:600]}")
            if problems[-1] is None:
                break
        if problems[0] is None:
            right += 1
        elif problems[-1] is None:
            wrong, cpu = wrong + 1, cpu or Runner("CPU")
            whose = whose_fault(cpu, jobs[0], given, plain, exact)
            print(f"WRONG  {name}: {problems[0]}. {whose}", flush=True)
        else:
            without["extreme" if any(x in name for x in EXTREME) else "ordinary"] += 1
            text = problems[-1].replace("without passes by", "on the GPU by")
            print(f"NPU    {name}, also without our passes: {text}", flush=True)
    for i, about in enumerate(LAYERS):
        if i % parts != part - 1:
            continue
        name = f"a Gated DeltaNet layer of {about[0]} with {about[1]} tokens"
        problem = check_layer(runner, passes, about, seed)
        right, wrong = right + (problem is None), wrong + (problem is not None)
        if problem:
            print(f"WRONG  {name}: {problem}", flush=True)
    print(f"CHECKED {right + wrong + sum(without.values())} on the NPU, {wrong} wrong")
    print(f"{right} right. Also wrong without passes: {without['ordinary']} with ordinary numbers,")
    print(f"{without['extreme']} with extreme ones. Not translated: {skipped}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("programs", nargs="*")
    parser.add_argument("--device", default="NPU", help="NPU, GPU or CPU")
    parser.add_argument("--passes", type=Path, default=HERE / "passes")
    parser.add_argument("--calls", type=int, default=50)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--random", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--part", default="1/1", help="with --check: 2/4 does the second quarter")
    parser.add_argument("--test", type=Path, help="for the loop: time against these passes")
    parser.add_argument("--family", choices=list(FAMILIES), help="for the loop: what counts")
    parser.add_argument("--profile", type=Path, help="for the loop: a file for the times")
    a = parser.parse_args()
    runner, passes = Runner(a.device), compiler.saved(a.passes)
    if a.check:
        check(runner, passes, a.random, a.seed, *map(int, a.part.split("/")))
    elif a.test:
        test(runner, passes, compiler.saved(a.test), a.family)
    elif a.profile:
        found = profile(runner, passes, *a.programs, family=a.family)
        a.profile.write_text(json.dumps(found), encoding="utf-8")
    else:
        show(runner, passes, a.programs, a.calls)
    runner.close()


def show(runner, passes, names, calls):
    suite = programs.SMALL | programs.PRACTICE | {f"npu-{k}": v for k, v in PRACTICE.items()}
    for name in names or programs.SMALL:
        fn, shapes = suite[name]
        args, row = programs.inputs(shapes), f"{name:24}"
        exact = as_row(tuple_of(fn(*(t.float() for t in args))))
        for way, used in (("plain", []), ("ours", passes)):
            try:
                found, ms = answers(fn, args, used, runner, calls)
            except (NotImplementedError, RuntimeError) as problem:
                row += f"  {way}: {str(problem).splitlines()[0][:90]}"
                continue
            off = typical(found - exact) / typical(exact)
            right = f"off by {off:.1e}" if off < 0.01 else f"WRONG ({off:.1e})"
            row += f"  {way}: {right}" + (f", {ms:.3f} ms" if calls else "")
        print(row, flush=True)


if __name__ == "__main__":
    main()
