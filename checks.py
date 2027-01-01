"""Check that passes keep the answers right. A change must pass all of this before it's timed.

    DEV=CL python checks.py                 every check, with 40 random programs
    DEV=CL python checks.py --random 200    more random programs, --seed picks which

Every answer is compared with the exact one, worked out in 32 bits, and with plain tinygrad's:

- Each value has to be the same kind (a number, NaN, infinity or minus infinity) as the exact answer
  or plain tinygrad's. They only disagree when 16 bits overflow, and then the exact one is fine too.
- The numbers have to be about as close to the exact answer as plain tinygrad's are, both at worst
  and typically.

For programs in 32 bits, plain tinygrad's own answer counts as the exact one. With very large
numbers it can be off itself. Then we work out the exact one in 64 bits, if the chip has them.
"""

import argparse
import contextlib
import importlib
import os
import random
import subprocess
import sys
import tempfile
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.helpers import Context
from tinygrad.renderer.ptx import asm_for_op
from tinygrad.uop.ops import Ops

import compiler
import models
import programs
from measure import answer
from programs import inputs

KINDS = ["normal", "large", "huge", "infinity", "nan", "zeros", "infinity in v", "nan in v"]


def kinds(x):
    """0 for a number, 1 for NaN, 2 for infinity, 3 for minus infinity."""
    return np.select([np.isnan(x), np.isposinf(x), np.isneginf(x)], [1, 2, 3])


class PlainCrashed(Exception):
    """tinygrad can't run this program on this chip, even without passes. No pass is to blame."""


def wrong(ours, plain, exact):
    """What is wrong with our answers, or None."""
    ours_kind, plain_kind, exact_kind = kinds(ours), kinds(plain), kinds(exact)
    bad = (ours_kind != plain_kind) & (ours_kind != exact_kind)
    # Where plain tinygrad is off by more than the whole number, NaN is no worse.
    ordinary = (plain_kind == 0) & (exact_kind == 0)
    far = np.zeros(bad.shape, bool)
    far[ordinary] = np.abs(plain[ordinary] - exact[ordinary]) > np.abs(exact[ordinary])
    bad &= ~(far & np.isnan(ours))
    if bad.any():
        i = int(bad.argmax())
        return f"{bad.sum()} of {bad.size} values: {ours[i]}, not {plain[i]} (exact: {exact[i]})"
    both = (ours_kind == 0) & (exact_kind == 0)
    fine = both & (plain_kind == 0)
    if not both.any():
        return None
    # 16 bits always round a bit, so allow a little more than plain tinygrad's error.
    for name, size in (("at worst", lambda x: np.abs(x).max(initial=0)), ("typically", typical)):
        error, plain_error = (size(ours[both] - exact[both]), size(plain[fine] - exact[fine]))
        if error > 1.5 * plain_error + 1e-3 * size(exact[both]) + 1e-3:
            return f"{name} off by {error:.3g}, and plain tinygrad by {plain_error:.3g}"
    return None


def typical(x):
    return float(np.sqrt(np.mean(x.astype("f8") ** 2))) if x.size else 0.0


def compare(fn, make, passes, noisy=False):
    """Check fn on inputs from make(0), make(1) and so on.

    With large numbers, rounding can flip which key wins, so one draw says little. Then we judge 4
    draws together, and if their error is too big, 64 new ones. Those count.
    """
    rows = getattr(fn, "by_row", False)
    problem = judge(fn, make, passes, range(4 if noisy else 1), rows)
    if problem and noisy and "off by" in problem:
        full = Device.DEFAULT == "CUDA" and all(a.dtype != dtypes.half for a in make(4))
        problem = judge(fn, make, passes, range(4, 68), exact_bits=64 if full else 32)
    return problem


def wrong_row(ours, plain, exact, length):
    """A row that is more than 1% off, where plain tinygrad isn't nearly as far off."""
    rows = [x.astype("f8").reshape(-1, length) for x in (ours, plain, exact)]
    size = np.sqrt((rows[2] ** 2).mean(1))
    fine = np.isfinite(np.stack(rows)).all((0, 2)) & (size > 1e-30)
    off, plain_off = (np.sqrt(((x - rows[2])[fine] ** 2).mean(1)) / size[fine] for x in rows[:2])
    bad = (off > 0.01) & (off > 20 * plain_off)
    if not bad.any():
        return None
    i = int(np.argmax(np.where(bad, off, 0)))
    text = f"{bad.sum()} of {len(size)} rows are off, one by {off[i]:.2g} of its size"
    return f"{text}, and plain tinygrad by {plain_off[i]:.2g}"


def widened(x, bits=32):
    """The same numbers in 32 bits, or in 64."""
    if x.dtype == dtypes.half or (bits == 64 and x.dtype == dtypes.float):
        return x.cast(dtypes.double if bits == 64 else dtypes.float).realize()
    return x


@contextlib.contextmanager
def in_64_bits():
    """tinygrad writes an approximate 64-bit division and root for NVIDIA, which don't exist there.
    This writes the exact ones, and works out exponentials step by step."""
    plain = dict(asm_for_op)
    for op, name in ((Ops.RECIP, "rcp"), (Ops.SQRT, "sqrt")):

        def exact(to, x, dtype, kind, op=op, name=name):
            return f"{name}.rn.f64 {to}, {x};" if kind == "f64" else plain[op](to, x, dtype, kind)

        asm_for_op[op] = exact
    try:
        # In this process and not from the cache on disk, or it may get tinygrad's own after all
        with Context(TRANSCENDENTAL=2, PARALLEL=0, CACHELEVEL=0):
            yield
    finally:
        asm_for_op.update(plain)


def too_often(ours, plain, exact):
    """Rounding makes a few draws far off, and a fault most of them. So look at the middle draw."""
    at_worst = [
        [np.abs(x - e).max() for x, e in zip(all_, exact, strict=True)] for all_ in (ours, plain)
    ]
    error, plain_error = (float(np.median(x)) for x in at_worst)
    if error > 3 * plain_error + 1e-6 * typical(np.concatenate(exact)):
        return f"in most draws off by {error:.3g} or more, and plain tinygrad by {plain_error:.3g}"
    return None


def judge(fn, make, passes, draws, by_row=False, exact_bits=32):
    """What is wrong with the answers for these draws together, or None. by_row is for programs
    with one answer: it also looks at every row of it. In 32 bits, the exact answer of a 32-bit
    program is plain tinygrad's own. With exact_bits=64 it also shows if that one is off."""
    ours, plain, exact, length = [], [], [], None
    for draw in draws:
        args = make(draw)
        wide = [widened(a, exact_bits) for a in args]
        try:
            plain.append(answer(fn, args))
            with in_64_bits() if exact_bits == 64 else contextlib.nullcontext():
                exact.append(answer(fn, wide))
        except Exception as problem:
            raise PlainCrashed(f"{type(problem).__name__}: {str(problem)[-300:]}") from problem
        with compiler.use(passes, strict=True):
            ours.append(answer(fn, args))
            if by_row and isinstance(out := fn(*args), Tensor) and out.ndim:
                length = out.shape[-1]
    found = [np.concatenate(x) for x in (ours, plain, exact)]
    if problem := wrong(*found):
        return problem
    if exact_bits == 64 and len(draws) > 1 and np.isfinite(found).all():
        return too_often(ours, plain, exact)
    return wrong_row(*found, length) if length else None


NOISY = ("large", "huge")


def by_row(fn):
    """Mark a program so that every row of its answer has to be right on its own."""
    fn.by_row = True
    return fn


def tensors(shapes, kind="normal", seed=0, dtype=dtypes.half):
    """Inputs of one kind. Bad values in v sit near the end, where most masks hide them."""
    seeds = seed if isinstance(seed, list) else [seed]
    values = [np.random.default_rng([*seeds, i]).normal(size=s) for i, s in enumerate(shapes)]
    if kind in NOISY:  # sums close to what fits in 16 bits, and sums far beyond it
        values = [v * (20 if kind == "large" else 200) for v in values]
    elif kind == "infinity":
        values[0].flat[3], values[1].flat[5] = np.inf, -np.inf
    elif kind == "nan":
        values[1].flat[7] = np.nan
    elif kind == "zeros":
        values = [v * 0 for v in values]
    elif kind.endswith("in v"):  # 0 * infinity is NaN, so skipping masked work could hide it
        values[2][0, 0, -min(5, shapes[2][2]), 0] = np.inf if "infinity" in kind else np.nan
    return [Tensor(v.astype("f4")).cast(dtype).realize() for v in values]


# ---- masks that are read from memory


def attend(q, k, v, mask):
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    hide = mask.dtype == dtypes.bool
    return (mask.where(scores, -float("inf")) if hide else scores + mask).softmax(-1) @ v


def partly_changed(q, k, v, in_memory=False):
    """Passes know what Tensor.ones holds, but not after someone wrote into it."""
    mask = Tensor.ones(q.shape[-2], k.shape[-2], dtype=dtypes.bool).contiguous()
    if in_memory:  # otherwise tinygrad turns the change into a formula
        mask.realize()
    mask[:, 8:24] = False
    return attend(q, k, v, mask.tril())


def partly_changed_in_memory(q, k, v):
    return partly_changed(q, k, v, in_memory=True)


def mask_from_memory(kind, batch, heads, queries, keys, dtype, seed=0):
    rng = np.random.default_rng([seed, 9])
    if kind == "added":
        return Tensor(rng.normal(size=(queries, keys)).astype("f4")).cast(dtype).realize()
    shape = (batch, heads, queries, keys) if kind == "per batch and head" else (queries, keys)
    allowed = rng.random(shape) > 0.5
    allowed[..., 0] = True  # every query can look at something
    return Tensor(allowed).realize()


MASKS = ["yes or no", "added", "per batch and head"]


# ---- masks with a formula. Causal masks also hide what is added to pad a size, and these don't.


def rows_and_columns(q, k):
    return Tensor.arange(q.shape[-2]).reshape(-1, 1), Tensor.arange(k.shape[-2])


def looks_ahead(q, k, v):
    rows, columns = rows_and_columns(q, k)
    return attend(q, k, v, columns >= rows)


def prefix(q, k, v):
    rows, columns = rows_and_columns(q, k)
    return attend(q, k, v, (columns < 24) | (columns <= rows))


def window_per_head(q, k, v):
    rows, columns = rows_and_columns(q, k)
    window = 8 * Tensor.arange(1, q.shape[1] + 1).reshape(-1, 1, 1)
    return attend(q, k, v, (columns <= rows) & (columns > rows - window))


FORMULAS = [looks_ahead, prefix, window_per_head]


# ---- sizes that are only known when the program runs. Language models work this way: one kernel
# for every length, so the number of earlier tokens is a variable and not a number.


def growing_memory(q, k, v, now, causal=False):
    """New tokens look at a memory of earlier ones, filled up to a point that moves."""
    until = UOp.variable("now", 0, k.shape[-2] - q.shape[-2]).bind(now) + q.shape[-2]
    k, v = k[:, :, :until], v[:, :, :until]
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    if causal:
        rows, columns = Tensor.arange(q.shape[-2]).reshape(-1, 1), Tensor.arange(until)
        scores = (columns <= rows + until - q.shape[-2]).where(scores, -float("inf"))
    return scores.softmax(-1) @ v


def growing_memory_causal(q, k, v, now):
    return growing_memory(q, k, v, now, causal=True)


def table_inputs(sizes, now, draw):
    """For programs.cached. What isn't filled yet is NaN, so reading too far shows."""
    q, k, v, *tables = tensors(programs.cache(*sizes), seed=draw)
    filled = Tensor.arange(sizes[4]).reshape(-1, 1) < now
    return [q, k, v, *(filled.where(t, float("nan")).cast(t.dtype).realize() for t in tables)]


# (batch, heads, heads that keys share, new tokens, room, numbers per token), and where they start
TABLES = [((1, 4, 2, 1, 80, 32), now) for now in (0, 1, 15, 16, 17, 63, 64, 79)]
TABLES += [((2, 3, 3, 1, 300, 24), now) for now in (0, 127, 128, 200, 299)]
TABLES += [((1, 4, 1, 5, 90, 32), now) for now in (0, 11, 59, 85)]
TABLES += [((1, 2, 2, 16, 528, 32), now) for now in (0, 16, 100, 512)]
TABLES += [((2, 6, 3, 1, 48, 24), now) for now in (0, 16, 30)]  # several texts, shared keys
TABLES += [((1, 8, 2, 3, 700, 32), now) for now in (0, 300, 697)]
TABLES += [((3, 4, 1, 4, 200, 16), now) for now in (7, 128)]


def some_queries(q, k, v, now):
    """The number of queries moves too. The answer goes into a table with room for all of them."""
    count = UOp.variable("count", 1, q.shape[-2]).bind(now)
    table = Tensor.zeros(*q.shape[:-1], v.shape[-1], dtype=v.dtype).contiguous().realize()
    table[:, :, :count].assign(programs.normal(q[:, :, :count], k, v)).realize()
    return table


def long_memory(q, k, v, beta, decay, state):
    """Chunk after chunk, so that small mistakes in the memory have time to add up."""
    found = []
    for at in range(0, q.shape[2], 16):
        part = [x[:, :, at : at + 16].contiguous() for x in (q, k, v, beta, decay)]
        out, state = programs.gated_deltanet(*part, state)
        out.realize(state)
        found.append(out)
    return (*found, state)


MOVING = {  # function: (queries, room for keys, where it is now)
    growing_memory: [(1, 512, 300), (32, 512, 77), (32, 512, 0), (100, 512, 412)],
    growing_memory_causal: [(1, 512, 300), (32, 512, 77), (64, 512, 256)],
    some_queries: [(64, 64, 64), (64, 128, 37), (300, 300, 1)],
}


def layer(x, weights):
    """A layer of a language model: 32-bit numbers times 16-bit weights."""
    return x @ weights.transpose(-1, -2)


def layer_after_norm(x, weights):
    """The same, with each token divided by its own size first."""
    x = x.cast(dtypes.float)
    return (x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()) @ weights.transpose(-1, -2)


IGNORED = {  # how large, and which numbers of a token
    "one ignored": (1e6, lambda i: i == 3),
    "one enormous": (1e12, lambda i: i == 3),
    "half ignored": (1e6, lambda i: i % 2 == 0),
    "most ignored": (1e6, lambda i: i % 8 != 5),
}


def gated_layer(x, weights, gate):
    """A layer whose products have a third factor, for example a gate per number or per token."""
    return (x.unsqueeze(-2) * weights * gate).sum(-1)


def gated_inputs(tokens, size, out, per_token, large, draw):
    """With large numbers, x * gate is too large for 32 bits, and x * weights * gate isn't. A pass
    that multiplies in another order makes every answer NaN or infinite."""
    x, w = layer_inputs(tokens, size, out, "normal", draw)
    pick = np.random.default_rng([draw, 2])
    gate = np.abs(pick.normal(size=(1, tokens, 1, 1) if per_token else (size,))) + 1
    if large:
        x, w, gate = (x * 1e20).realize(), (w * 0.02).realize(), gate * 1e19
    return [x, w, Tensor(gate.astype("f4")).realize()]


def layer_inputs(tokens, size, out, kind, draw):
    x = np.random.default_rng([draw, 0]).normal(size=(1, tokens, size))
    w = np.random.default_rng([draw, 1]).normal(size=(out, size)) * 0.05
    if kind == "every size":  # some tokens are enormous and some tiny, so 16 bits can't hold them
        x *= 10.0 ** np.linspace(-20, 30, tokens)[None, :, None]
    elif kind == "one large number":
        x[:, :, 3] = 1e5
    elif kind in IGNORED:
        # The weights skip the large numbers, so the answer is made of the others alone. A pass that
        # scales a token by a large number can round those away without anybody noticing.
        size_of_large, skipped = IGNORED[kind]
        x[:, :, skipped(np.arange(size))] = size_of_large
        w[:, skipped(np.arange(size))] = 0
    elif kind == "sums overflow":
        x[:, -2:] = 3e38
        w = np.abs(w)
    elif kind == "infinity":
        x[0, -1, 5], w[2, 7] = np.inf, -np.inf
    elif kind == "nan":
        x[0, -1, 5], w[2, 7] = np.nan, np.nan
    elif kind == "zeros":
        x *= 0
    with np.errstate(over="ignore"):
        x, w = Tensor(x.astype("f4")), Tensor(w.astype("f4"))
    return [x.realize(), w.cast(dtypes.half).realize()]


LAYER = [
    "normal",
    "every size",
    "one large number",
    *IGNORED,
    "sums overflow",
    "infinity",
    "nan",
    "zeros",
]
NORM_SIZES = [(1, 256, 512), (1, 1024, 3584), (1, 3584, 1024), (16, 1024, 512)]
LAYER_SIZES = [(16, 128, 96), (128, 256, 512), (61, 192, 256), (1, 256, 128)]


# ---- mistakes that random programs find too rarely. Each of these was once in an accepted pass.


def tiny_weight(draw, key=-6.9):
    """One key gets a weight of about 3e-5, and its v is infinite, so the answer is infinite too.
    Some chips round everything below 6.1e-5 to 0 in 16 bits (2 ** -14, the smallest normal
    number), and 0 * infinity is NaN."""
    q, k, v = tensors([(1, 2, 64, 32), (1, 2, 256, 32), (1, 2, 256, 32)], "infinity in v", draw)
    first = Tensor.arange(32) == 0
    row = Tensor.arange(256).reshape(-1, 1) == 256 - 5  # where tensors() puts the infinity
    q, k = first.where(4, q * 0.1), first.where(row.where(key, 0), k * 0.1)
    return [x.cast(dtypes.half).realize() for x in (q, k, v)]


def tiny_weight_in_the_middle(draw):
    """The same, but only the rows in the middle of a sliding window see this key."""
    q, k, v = tensors([(1, 2, 320, 32)] * 3, "zeros", draw)
    first, row = Tensor.arange(32) == 0, Tensor.arange(320).reshape(-1, 1) == 160
    q, k = first.where(4, q), first.where(row.where(-6.9, 0), k)
    v = ((Tensor.arange(32) == 0) & row).where(float("inf"), v)
    return [x.cast(dtypes.half).realize() for x in (q, k, v)]


def no_weight(draw):
    """The same key, but infinitely unlike every query. Now 0 * infinity is right, so all is NaN."""
    return tiny_weight(draw, key=-float("inf"))


def all_one_sign(draw):
    """An infinity is written into the memory and read with positive numbers only. That is infinite,
    not infinity - infinity."""
    q, k, *rest = tensors(programs.recurrent(1, 2, 8, 32, 32), "infinity in v", draw)
    return [(x.abs() + 0.01).cast(dtypes.half).realize() for x in (q, k)] + rest


def second_look(needs_answers):
    """A recurrent memory is overwritten, and something still needs what was in it before. If that
    also needs the answers, one kernel can't both give the answers and overwrite the memory."""

    def fn(q, k, v, state):
        state = (state + 0).contiguous().realize()  # our own copy, because we write into it
        memory, found = state, []
        for t in range(q.shape[2]):
            key = k[:, :, t].unsqueeze(-2)
            wrong = v[:, :, t].unsqueeze(-1) - (memory * key).sum(-1, keepdim=True)
            memory = memory * 0.9 + wrong * key * 0.1
            found.append((memory * q[:, :, t].unsqueeze(-2)).sum(-1))
        out = Tensor.stack(*found, dim=2).contiguous()
        second = ((out if needs_answers else q) @ state.transpose(-1, -2)).contiguous()
        state.assign(memory)
        return second, out, state

    return fn


def one_place(which):
    """All tokens' queries, keys or values use one place in memory, which each token overwrites. One
    kernel for several tokens would need that place as it was at different times."""

    def fn(q, k, v, state):
        given, memory, found = [q, k, v], state, []
        place = given[which][:, :, :1].contiguous().realize()
        for t in range(q.shape[2]):
            now = [x[:, :, t : t + 1] for x in given]
            if t:
                place.assign(now[which])
            now[which] = place
            query, key, value = now
            wrong = value.squeeze(2).unsqueeze(-1) - (memory * key).sum(-1, keepdim=True)
            memory = memory * 0.9 + wrong * key * 0.1
            found.append((memory * query).sum(-1).contiguous())
        return (*found, memory.contiguous())

    return fn


def memory_inputs(tokens, draw):
    pick = np.random.default_rng(draw)
    shapes = [(1, 2, tokens, 32)] * 3 + [(1, 2, 32, 32)]  # q, k, v and the memory
    return [Tensor(pick.normal(size=s).astype("f4") * 0.3).realize() for s in shapes]


def over_an_input(which):
    """The answer goes into the memory that the queries, keys or values are read from."""

    def fn(*inputs):
        inputs = [(x + 0).contiguous().realize() for x in inputs]
        return inputs[which].assign(programs.normal(*inputs))

    return fn


def first_block(draw):
    """At this size, only a number in memory says whether a loop is skipped for the first rows."""
    return tensors([(1, 4, 128, 128)] * 3, seed=draw)


# ---- random programs


def random_program(seed):
    """A kind of attention, sizes, numbers and a mask, all picked by the seed."""
    pick = random.Random(seed)
    fn = pick.choice([programs.normal, programs.causal, programs.sliding_window, attend, attend])
    others = [programs.grouped_query, programs.linear, programs.all_masked]
    fn = pick.choice([fn, fn, fn, pick.choice(FORMULAS), *others])
    batch, heads = pick.choice([1, 1, 2, 3]), pick.choice([1, 2, 4, 6])
    sizes = [16, 32, 64, 128, 256, 320, pick.randint(1, 400), pick.randint(1, 400)]
    queries, keys = pick.choice(sizes), pick.choice(sizes)
    if fn is programs.linear or pick.random() < 0.6:
        keys = queries
    dim = pick.choice([16, 32, 48, 64, 128, pick.randint(1, 100)])
    kv_heads = pick.choice([h for h in (1, 2, 3) if heads % h == 0])
    kv_heads = kv_heads if fn is programs.grouped_query else heads
    kind, dtype = (pick.choice(["normal", *KINDS]), pick.choice([dtypes.half] * 3 + [dtypes.float]))
    mask = pick.choice(MASKS) if fn is attend else None
    shapes = [(batch, heads, queries, dim)] + [(batch, kv_heads, keys, dim)] * 2

    def make(draw):
        args = tensors(shapes, kind, [seed, draw], dtype)
        sizes = batch, heads, queries, keys
        return args + ([mask_from_memory(mask, *sizes, dtype, seed)] if mask else [])

    bits = "16" if dtype == dtypes.half else "32"
    text = f"{fn.__name__}, queries {shapes[0]}, keys {shapes[1]}, {bits} bits, {kind}"
    return text + (f", mask: {mask}" if mask else ""), fn, make, kind in NOISY


# ---- all of it


def everything(suite, randoms=40, seed=0):
    """Yields (name, function, a function that makes its inputs, is rounding noisy)."""
    for name, (fn, shapes) in suite.items():
        for bits, dtype in (("16", dtypes.half), ("32", dtypes.float)):
            yield (f"{name}, {bits} bits", fn, lambda _, s=shapes, d=dtype: inputs(s, d), False)
    for name, (fn, shapes) in programs.EDGES.items():
        for kind in KINDS:

            def bad_inputs(draw, s=shapes, k=kind):
                return tensors(s, k, draw)

            yield f"{name}, {kind}", fn, bad_inputs, kind in NOISY
    for batch, queries, keys in UNEVEN:
        shapes = [(batch, 2, queries, 32)] + [(batch, 2, keys, 32)] * 2
        size = f"batch {batch}, {queries} queries, {keys} keys"
        for fn in (programs.normal, *FORMULAS):
            yield (
                f"{fn.__name__}, {size}",
                fn,
                lambda draw, s=shapes: tensors(s, seed=draw),
                False,
            )
        for kind in MASKS:

            def with_mask(draw, s=shapes, k=kind, z=(batch, 2, queries, keys)):
                return [*tensors(s, seed=draw), mask_from_memory(k, *z, dtypes.half, draw)]

            yield f"mask from memory ({kind}), {size}", attend, with_mask, False
    for fn, places in MOVING.items():
        for queries, keys, now in places:
            shapes = [(1, 4, queries, 32)] + [(1, 4, keys, 32)] * 2
            text = f"{fn.__name__}, {queries} queries, room for {keys} keys, now {now}"

            def moving(*args, f=fn, n=now):
                return f(*args, n)

            yield text, moving, lambda draw, s=shapes: tensors(s, seed=draw), False
    for sizes, now in TABLES:
        text = "cached, {} x {} heads ({} for keys), {} new, room for {}, size {}".format(*sizes)
        makes = partial(table_inputs, sizes, now)
        yield f"{text}, now {now}", partial(programs.cached, now=now), makes, False
    for fn in (partly_changed, partly_changed_in_memory):
        yield (fn.__name__, fn, lambda draw: tensors([(1, 2, 64, 32)] * 3, seed=draw), False)
    yield "a mask that hides the first block", programs.all_masked, first_block, False
    long = programs.recurrent(1, 2, 256, 32, 32)
    yield ("256 tokens of recurrent memory", long_memory, lambda d: tensors(long, seed=d), False)
    # As many tokens as numbers per key and value, so queries and keys look like the memory table.
    square = programs.recurrent(1, 2, 32, 32, 32)
    text = "32 tokens of recurrent memory, 32 numbers each"
    yield text, programs.gated_deltanet, lambda draw: tensors(square, seed=draw), False
    for name in ("tiny", "tiny-shared"):  # the second has heads that share keys, like the real one
        for chunk in (8, 16):
            fn, weights = models.tiny_answers(name, chunk)
            text = f"a {name} Qwen3.5, chunks of {chunk}"
            yield text, fn, lambda _, w=weights: w, False
    for sizes in LAYER_SIZES:
        for kind in LAYER:
            text = "a layer with {} tokens, {} numbers in and {} out".format(*sizes)
            yield f"{text}, {kind}", layer, partial(layer_inputs, *sizes, kind), False
    for sizes in ((64, 128, 96), (128, 256, 512)):
        for per_token, large in ((False, False), (False, True), (True, False), (True, True)):
            text = "a layer with {} tokens, {} numbers in and {} out".format(*sizes)
            text += f", and a gate per {'token' if per_token else 'number'}"
            make = partial(gated_inputs, *sizes, per_token, large)
            yield (
                text + (", products too large halfway" if large else ""),
                gated_layer,
                make,
                False,
            )
    for sizes in NORM_SIZES:  # large ones too, because passes plan those differently
        for kind in ("normal", "infinity", "nan", "zeros"):
            text = "a norm and a layer with {} tokens, {} numbers in and {} out".format(*sizes)
            yield (f"{text}, {kind}", layer_after_norm, partial(layer_inputs, *sizes, kind), False)
    for tokens in (1, 4, 16):
        for needs in (True, False):
            text = f"the old memory is read after it's overwritten, {tokens} tokens"
            text += ", together with the answers" if needs else ""
            yield text, second_look(needs), partial(memory_inputs, tokens), False
    for which, name in enumerate(("queries", "keys", "values")):
        for tokens in (2, 4):
            text = f"all tokens' {name} use one place in memory, {tokens} tokens"
            yield text, one_place(which), partial(memory_inputs, tokens), False
    yield "a weight below 2 ** -14, infinity in v", programs.normal, tiny_weight, False
    # Each weight is small here. An accepted pass once lost those below 2 ** -14, an error of 1%.
    long_text = [(1, 2, 64, 32), (1, 2, 2048, 32), (1, 2, 2048, 32)]
    yield ("2,048 keys", programs.normal, lambda draw: tensors(long_text, seed=draw), False)
    middle = programs.sliding_window, tiny_weight_in_the_middle, False
    yield "a weight below 2 ** -14 in a sliding window, infinity in v", *middle
    yield "infinity in the same place of k and v", programs.normal, no_weight, False
    text = "recurrent memory read with one sign, infinity in v"
    yield text, programs.gated_deltanet, all_one_sign, False
    many = [(1, 8, 2048, 16)] * 3  # overwriting numbers too early only shows with many teams
    for which, name in enumerate(["queries", "keys", "values"]):
        text = f"the answer written over the {name}"
        yield text, over_an_input(which), lambda draw: tensors(many, seed=draw), False
    for path in sorted((Path(__file__).parent / "breaks").glob("*.py")):  # see breaker.py
        import breaker

        case = breaker.load(path)
        yield f"found by an agent: {path.stem}", by_row(case.program), case.make, False
    for i in range(seed, seed + randoms):
        text, *rest = random_program(i)
        yield f"random program {i} ({text})", *rest


UNEVEN = [(3, 64, 64), (1, 64, 48), (2, 48, 80), (2, 61, 125), (1, 250, 101), (1, 16, 16)]


def run(suite, passes, randoms=40, seed=0, part=1, parts=1):
    """Yields (name, what is wrong or None) for one part of the checks."""
    for i, (name, *check) in enumerate(everything(suite, randoms, seed)):
        if i % parts == part - 1:
            fn, make, noisy = check
            print(f"NOW    {name}", flush=True)  # so we know which one it was if this gets stuck
            try:
                yield name, compare(fn, make, passes, noisy)
            except PlainCrashed as problem:
                print(f"SKIPPED  {name}: plain tinygrad crashes too: {problem}", flush=True)
            except Exception as problem:  # noqa: BLE001, a pass broke the compiler or the GPU code
                text = f"{type(problem).__name__}{where(problem)}: {str(problem)[-300:]}"
                yield name, f"it crashed with {text}"


def where(problem):
    """The last line of a pass that a crash went through, if any."""
    steps = traceback.walk_tb(problem.__traceback__)
    ours = [(f, line) for f, line in steps if isinstance(f.f_globals.get("CHIPS"), tuple)]
    return f" in {Path(ours[-1][0].f_code.co_filename).name}, line {ours[-1][1]}" if ours else ""


def in_parallel(device, passes, randoms, seed, parts=4, held_out=False, enough=None):
    """Every check, split over a few processes. Returns how many there were, and what is wrong.

    With enough=8 it stops once that many are wrong.
    """
    command = [sys.executable, __file__, "--passes", str(passes), "--random", str(randoms)]
    command += ["--seed", str(seed)] + ["--held-out"] * held_out
    env, started = os.environ | {"DEV": device}, []
    for part in range(1, parts + 1):
        # Into a file, because a full pipe would make the process wait.
        output = tempfile.TemporaryFile("w+", encoding="utf-8")  # noqa: SIM115
        process = subprocess.Popen(
            [*command, "--part", f"{part}/{parts}"], env=env, stdout=output, stderr=output
        )
        started.append((process, output))
    count, problems, end, stopped = 0, [], time.time() + 300 + 5 * randoms, False
    while any(process.poll() is None for process, _ in started) and time.time() < end:
        time.sleep(0.5)
        if (
            enough
            and sum(models.so_far(output).count("WRONG  ") for _, output in started) >= enough
        ):
            stopped = True
            break
    for process, output in started:
        process.kill()
        process.wait()
        found = models.so_far(output).splitlines()
        problems += [x.removeprefix("WRONG  ") for x in found if x.startswith("WRONG  ")]
        done = [x for x in found if x.startswith("CHECKED ")]
        if done:
            count += int(done[0].split()[1])
        elif not stopped:
            at = [x.removeprefix("NOW    ") for x in found if x.startswith("NOW    ")][-1:]
            text = "\n".join(x for x in found[-15:] if not x.startswith("NOW    "))
            problems.append(f"The checks got stuck or crashed at: {''.join(at)}\n{text}")
    return count, problems


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--passes", help="a folder of passes. Default: passes/")
    parser.add_argument("--random", type=int, default=40, help="how many random programs")
    parser.add_argument("--seed", type=int, default=0, help="the first random program's number")
    parser.add_argument("--part", default="1/1", help="2/4 does the second quarter")
    parser.add_argument("--held-out", action="store_true", help="the programs agents never get")
    a = parser.parse_args()
    np.seterr(invalid="ignore")
    part, parts = map(int, a.part.split("/"))
    passes = compiler.saved(a.passes) if a.passes else compiler.saved()
    suite = programs.SMALL | programs.PRACTICE
    suite |= {f"{name} (full size)": x for name, x in programs.ALL_FAMILIES.items()}
    if a.held_out:
        held_out = importlib.import_module("held_out")
        suite = held_out.HELD_OUT | held_out.RECURRENT | held_out.CACHE
    count, failed = 0, 0
    for name, problem in run(suite, passes, a.random, a.seed, part, parts):
        count, failed = count + 1, failed + bool(problem)
        if problem:
            print(f"WRONG  {name}: {problem}", flush=True)
    print(f"CHECKED {count} on {Device.DEFAULT}, {failed} wrong")
    raise SystemExit(failed > 0)


if __name__ == "__main__":
    main()
