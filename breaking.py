"""What breaker.py and hunt.py need to know about the Intel NPU. tinygrad makes the graph and the
exact answer on another chip, and npu.py runs the graph on the NPU.

The NPU has 16 bits and loses some infinities and NaNs by itself. So a pass is only at fault if the
NPU gets the same program right without it, as in `check` in npu.py.
"""

import random
from functools import partial

import numpy as np
from tinygrad import Tensor, dtypes

import checks
import npu
import programs
from judging import explained, wrong, wrong_row
from measure import answer
from parts import PlainCrashed

HALF = 2.0**-11  # one unit of rounding in the NPU's 16 bits
runner = None  # OpenVINO on the NPU, started by the first program


def on_npu(job, given):
    """The NPU's answer. A chip that is gone is no find, so then everything stops."""
    global runner
    runner = runner or npu.Runner()
    try:
        return npu.as_row(runner(*job, given)[0])
    except RuntimeError as problem:
        if "DEVICE_LOST" in str(problem) or "runner stopped" in str(problem):
            raise SystemExit(f"The NPU is gone, so stop: {str(problem)[:300]}") from problem
        raise


def problem_of(program, args, passes):
    """(what is wrong with the passes' answer or None, a note, the passes that did something)"""
    given, changed = [a.numpy() for a in args], []
    floats = [a.dtype in npu.FLOATS for a in args]
    try:
        out = program(*args)
        length = out.shape[-1] if isinstance(out, Tensor) and out.ndim else None
        plain, exact = (
            answer(program, [a.cast(d).realize() if a.dtype in npu.FLOATS else a for a in args])
            for d in npu.FLOATS
        )
        without = npu.translate(program, args)
    except Exception as problem:
        raise PlainCrashed(f"{type(problem).__name__}: {str(problem)[-300:]}") from problem
    try:
        job = npu.translate(program, args, passes, changed)
    except (NotImplementedError, KeyError) as problem:
        return f"npu.py can only translate it without the passes: {str(problem)[:300]}", None, []
    changed = [name.split(".")[-1] for name in changed]
    if job == without:
        return None, None, []

    def judged(ours):
        row = wrong_row(ours, plain, exact, length) if length else None
        return wrong(ours, plain, exact) or row

    try:
        ours = on_npu(job, given)
        problem = judged(ours)
    except RuntimeError as crash:
        ours, problem = None, f"it stopped with {' '.join(str(crash).split())[:300]}"
    if not problem:
        return None, None, changed
    try:
        also = judged(on_npu(without, given))
    except RuntimeError as crash:
        raise PlainCrashed(f"RuntimeError: {str(crash)[:300]}") from crash
    if also:
        return None, f"The NPU is also wrong without passes: {also}", changed
    if ours is None or not np.isfinite(ours).all():
        return problem, None, changed
    pick = np.random.default_rng(0)

    def moved(x, is_float):
        if not is_float:
            return Tensor(x).realize()
        return Tensor(x.astype("f4") * (1 + HALF * pick.choice([-1, 1], x.shape)).astype("f4"))

    moves = [[moved(*x).realize() for x in zip(given, floats, strict=True)] for _ in range(4)]
    tried = [answer(program, x) for x in moves]
    if explained(ours, exact, tried, length or 1):
        return None, f"Only rounding: {problem}", changed
    return problem, None, changed


# ---- random programs for hunt.py


def gate(x, weights):
    """A layer with a gate, as language models write it."""
    return (x @ weights.transpose(-1, -2)).sigmoid()


def gate_times(x, weights):
    made = x @ weights.transpose(-1, -2)
    return made.sigmoid() * made


def only_sigmoid(x, weights):
    return x.sigmoid()


def norm(x, weights):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


def norm_and_root(x, weights):
    return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def norm_then_gate(x, weights):
    return (norm(x, weights) @ weights.transpose(-1, -2)).sigmoid()


LAYERS = [checks.layer_after_norm, gate, gate_times, only_sigmoid, norm, norm_and_root]
LAYERS += [norm_then_gate]
ODD = [np.inf, -np.inf, np.nan, 0.0, 1e-7, 1e-4, 300.0, -6e4, 6e4]


def numbers(pick, shape, seeds, dtype):
    """Normal numbers, and often something rare: another size, one odd value, a whole odd row."""
    x = np.random.default_rng(seeds).normal(size=shape)
    kind = pick.choice(["normal"] * 4 + ["size", "size", "one", "one", "row", "equal", "rows"])
    odd, at = pick.choice(ODD), tuple(pick.randrange(n) for n in shape)
    if kind == "size":
        x *= 10 ** pick.uniform(-6, 3)
    elif kind == "one":
        x[at] = odd
    elif kind == "row":
        x[at[:-1]] = odd
    elif kind == "rows":  # from some token on, as with padding
        x[..., at[-2] :, :] = odd
    elif kind == "equal":
        x[:] = pick.choice([0.0, 1.0, -3.0])
    text = kind if kind in ("normal", "size", "equal") else f"{kind} {odd}"
    return Tensor(x.astype("f4")).cast(dtype).realize(), text


def random_case(seed, about):
    """(what it is, program, make) for a random program that the pass `about` may change."""
    pick = random.Random(f"hunt {seed}")
    dtype, mask, more = pick.choice([dtypes.half] * 3 + [dtypes.float]), None, {}
    if about == "whole_steps":
        fn = pick.choice(LAYERS)
        size, out = (pick.choice([16, 64, 96, 128, 256, 1024, pick.randint(2, 600)]) for _ in "ab")
        lead = pick.choice([(1,), (1,), (2,), (1, 4), (2, 3)])
        shapes = [(*lead, pick.choice([1, 2, 16, pick.randint(1, 130)]), size), (out, size)]
    elif about == "softmax_trips":
        fn = pick.choice([programs.normal, programs.causal, programs.sliding_window])
        fn = pick.choice([fn, checks.attend, checks.attend, programs.grouped_query, None])
        fn = fn or pick.choice([programs.all_masked, *checks.FORMULAS])
        batch, heads = pick.choice([1, 1, 2, 3]), pick.choice([1, 2, 4, 6, 8])
        sizes = [128, 256, 512, 1024, *(pick.randint(2, 1100) for _ in range(4))]
        queries = keys = pick.choice(sizes)
        if pick.random() < 0.3:
            keys = pick.choice(sizes)
        dim = pick.choice([16, 32, 64, pick.randint(1, 100)])
        kv_heads = pick.choice([h for h in (1, 2, 3, 4) if heads % h == 0])
        kv_heads = kv_heads if fn is programs.grouped_query else heads
        shapes = [(batch, heads, queries, dim)] + [(batch, kv_heads, keys, dim)] * 2
        if fn is checks.attend:
            mask = pick.choice(checks.MASKS)
            more = dict(batch=batch, heads=heads, queries=queries, keys=keys)
    else:
        raise ValueError(f"No random programs for {about} yet")
    state = pick.getstate()

    def make(draw, told=None):
        again = random.Random()
        again.setstate(state)  # every draw has the same kinds of numbers, and other numbers
        made = [numbers(again, s, [seed, draw, i], dtype) for i, s in enumerate(shapes)]
        if told is not None:
            told.extend(text for _, text in made)
        last = [checks.mask_from_memory(mask, dtype=dtype, seed=draw, **more)] if mask else []
        return [x for x, _ in made] + last

    make(0, kinds := [])
    bits = "16" if dtype == dtypes.half else "32"
    return f"{fn.__name__}, mask {mask}, {shapes}, {bits} bits, {kinds}", partial(fn), make
