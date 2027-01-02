"""What breaker.py and hunt.py need to know about PyTorch."""

import random
from functools import partial

import numpy as np
import torch

import checks
import compiler
import programs
from checks import FORMULAS, LEFT_ALONE, MASKS, SIGMOIDS, WRITTEN, answer, is_float
from judging import explained
from parts import PlainCrashed

UNIT = {torch.half: 2.0**-11, torch.bfloat16: 2.0**-8, torch.float: 2.0**-24}
MASKED = [*WRITTEN[:4]]  # softmax attention that hides something, in four ways of writing it


def problem_of(program, args, passes):
    """(what is wrong with the passes' answer or None, a note, the passes that did something)"""
    wide = [a.double() if is_float(a) else a for a in args]
    try:
        plain, exact = answer(program, args), answer(program, wide)
        out = program(*[a.clone() for a in args])
        torch._dynamo.reset()
        compiled = answer(compiler.compile(compiler.fresh(program), []), args)
    except Exception as problem:
        raise PlainCrashed(f"{type(problem).__name__}: {str(problem)[-300:]}") from problem
    first = out[0] if isinstance(out, tuple) else out
    length = out.shape[-1] if isinstance(out, torch.Tensor) and out.ndim else None
    torch._dynamo.reset()
    compiler.fired.clear()
    ours = answer(compiler.compile(compiler.fresh(program), passes, strict=True), args)
    changed = list(compiler.fired)
    if not changed:
        return None, None, changed
    # It has to be worse than both of PyTorch's own ways, and than its steps done exactly
    for other in (plain, compiled, None):
        other = checks.library_right(program, [args], plain, exact) if other is None else other
        problem = checks.judge(ours, other, exact, length, False, first.dtype)
        if not problem:
            return None, None, changed
    pick = np.random.default_rng(0)

    def moved(a):
        if not is_float(a):
            return a
        step = torch.from_numpy(pick.choice([-1.0, 1.0], a.shape)).to(a.device)
        return a.double() * (1 + UNIT[a.dtype] * step)

    tried = [answer(program, [moved(a) for a in args]).cpu().numpy() for _ in range(4)]
    if explained(ours.cpu().numpy(), exact.cpu().numpy(), tried, length or 1):
        return None, f"Only rounding: {problem}", changed
    return problem, None, changed


# ---- random programs for hunt.py


def numbers(pick, shape, seeds, dtype):
    """Normal numbers, and often something rare: another size, one odd value, a whole odd row."""
    x = np.random.default_rng(seeds).normal(size=shape)
    kind = pick.choice(["normal"] * 4 + ["size", "size", "one", "one", "row", "equal", "rows"])
    odd = pick.choice([np.inf, -np.inf, np.nan, 0.0, 1e-7, 300.0, -6e4, 6e4])
    at = tuple(pick.randrange(n) for n in shape)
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
    return torch.from_numpy(x).to(programs.DEVICE, dtype), text


def after(way, kind):
    """What a model may do with the answer."""

    def program(q, k, v):
        out = way(q, k, v)
        first = out[0] if isinstance(out, tuple) else out
        if kind == "heads together":
            return first.transpose(1, 2).flatten(2)
        if kind == "add q" and first.shape == q.shape:
            return first + q
        return first * 0.5 if kind == "half" else out

    return program


def random_case(seed, about):
    """(what it is, program, make) for a random program that the pass `about` may change."""
    pick = random.Random(f"hunt {seed}")
    if about == "fuse_sigmoid":
        formulas = [f for f in FORMULAS if f is not checks.reads_the_weights]
        masked, plain = SIGMOIDS, [programs.sigmoid, programs.sigmoid_causal, *formulas]
    elif about == "skip_hidden":
        masked, plain = MASKED, [programs.causal, programs.sliding_window]
        plain += [programs.sliding_window_given, checks.reads_the_weights]
    else:
        raise ValueError(f"No random programs for {about} yet")
    name = None
    if pick.random() < 0.7:
        way, name = pick.choice(masked), pick.choice([*MASKS, *MASKS, *LEFT_ALONE, "causal"])
        masks = MASKS | LEFT_ALONE | {"causal": lambda q, k: programs.ones(q, k).tril()}
        fn = partial(way, mask=masks[name])
    else:
        fn = way = pick.choice(plain)
    batch, heads = pick.choice([1, 1, 2, 3]), pick.choice([1, 2, 3, 4, 8])
    sizes = [128, 256, 512, 1024, *(pick.randint(2, 1100) for _ in range(4))]
    queries = keys = pick.choice(sizes)
    if pick.random() < 0.3:
        keys = pick.choice(sizes)
    dim = pick.choice([16, 32, 64, 128, pick.randint(1, 140)])
    wide = dim if pick.random() < 0.8 or way is checks.in_a_layer else pick.randint(1, 140)
    dtype = pick.choice([torch.half] * 3 + [torch.bfloat16, torch.float])
    shapes = [(batch, heads, queries, dim), (batch, heads, keys, dim), (batch, heads, keys, wide)]
    then = pick.choice(["nothing"] * 3 + ["heads together", "add q", "half"])
    state = pick.getstate()

    def make(draw, told=None):
        again = random.Random()
        again.setstate(state)  # every draw has the same kinds of numbers, and other numbers
        made = [numbers(again, s, [seed, draw, i], dtype) for i, s in enumerate(shapes)]
        if told is not None:
            told.extend(text for _, text in made)
        return [x for x, _ in made]

    make(0, kinds := [])
    text = f"{way.__name__}, mask {name}, {shapes}, {dtype}, {kinds}, then {then}"
    return text, after(fn, then), make
