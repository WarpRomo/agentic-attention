"""Check that passes never change an answer. Every set of passes has to get through this.

    DEV=CUDA python xla/checks.py --random 250                the passes in passes/
    DEV=CPU python xla/checks.py --passes some/folder         other ones, on the CPU

Each program runs without passes, with them, and in 64 bits. Then our answer has to be about as
close to the exact one as the answer without passes, and infinities and NaNs have to be in the same
places. judging.py decides that, the same for every compiler.
"""

import collections
import importlib
import os
import random
import sys
from functools import partial
from pathlib import Path

# Compile faster, but only for the checks. Timing needs the kernels that XLA picks by trying them.
if __name__ == "__main__":
    faster_to_compile = " --xla_gpu_autotune_level=0"
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + faster_to_compile
sys.path.append(str(Path(__file__).resolve().parent.parent))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import compiler  # noqa: E402
import parts  # noqa: E402
import programs  # noqa: E402
from judging import wrong, wrong_row  # noqa: E402
from parts import PlainCrashed, command_line, one_part  # noqa: E402
from programs import builtin, causal_mask, far, hidden, scores_of, window_mask  # noqa: E402

KINDS = [
    "normal",
    "large",
    "huge",
    "infinity",
    "nan",
    "zeros",
    "infinity in v",
    "nan in v",
]
KINDS += ["infinity in k"]
BIG = {"large": 20, "huge": 200}
FLOATS = ("f2", "f4", "bfloat16")
DRAWS = 4  # with large numbers, rounding can flip which key wins, so we judge a few draws together
used = collections.Counter()  # in how many checks each pass changed something


def row(out):
    """All numbers of an answer, in one row."""
    return np.concatenate([np.asarray(x.astype("f8")).ravel() for x in jax.tree.leaves(out)])


def in_64_bits(a):
    return jnp.asarray(a, "f8") if jnp.issubdtype(a.dtype, jnp.floating) else a


def compare(fn, make, passes, noisy=False):
    """What is wrong with the answers, or None."""
    draws = [make(i) for i in range(DRAWS if noisy else 1)]
    try:
        with jax.enable_x64(True):
            exact = [fn(*map(in_64_bits, args)) for args in draws]
            exact = np.concatenate([row(x) for x in exact])
        plain = jax.jit(fn)
        plain = [plain(*args) for args in draws]
        first = jax.tree.leaves(plain[0])[0]
    except Exception as problem:
        raise PlainCrashed(f"{type(problem).__name__}: {str(problem)[-300:]}") from problem
    changed = compiler.change(fn, passes, True, draws[0], {})
    by = list(compiler.fired)
    used.update(set(by))
    if not by:
        return None  # no pass did anything, so this is JAX's own
    changed = jax.jit(changed)
    with jax.enable_x64(True):
        ours = np.concatenate([row(x) for x in [changed(*args) for args in draws]])
        plain = np.concatenate([row(x) for x in plain])
        rounded = np.asarray(jnp.asarray(exact).astype(first.dtype).astype("f8"))
    exact = np.where(np.isinf(rounded), rounded, exact)  # too large for this type: infinity
    found = [x.astype("f4") for x in (ours, plain, exact)]
    one_answer = len(leaves := jax.tree.leaves(changed(*draws[0]))) == 1
    if leaves[0].dtype != first.dtype:
        return f"the answer's type is {leaves[0].dtype} and should be {first.dtype}"
    return wrong(*found) or (
        wrong_row(*found, first.shape[-1]) if one_answer and not noisy else None
    )


def tensors(shapes, kind="normal", seed=0, dtype=programs.FLOAT):
    """Inputs of one kind. Bad values in v sit near the end, where most masks hide them."""
    seeds = seed if isinstance(seed, list) else [seed]
    values = [np.random.default_rng([*seeds, i]).normal(size=s) for i, s in enumerate(shapes)]
    if kind in BIG:
        values = [v * BIG[kind] for v in values]
    elif kind == "infinity":
        values[0].flat[3], values[1].flat[5] = np.inf, -np.inf
    elif kind == "nan":
        values[1].flat[7] = np.nan
    elif kind == "zeros":
        values = [v * 0 for v in values]
    elif kind == "infinity in k":  # some tokens see no other keys, and then they get NaN
        half = shapes[1][-2] // 2
        values[1][..., :4, 0] = values[1][..., -half:, 0] = -np.inf
    elif kind.endswith("in v"):  # 0 * infinity is NaN, so skipping masked work could hide it
        values[2][..., -min(5, shapes[2][-2]), 0] = np.inf if "infinity" in kind else np.nan
    return [jnp.asarray(v.astype("f4")).astype(dtype) for v in values]


# ---- masks. The first ones hide most of it, and are the same for every input


def both_sides(q, k):
    return jnp.abs(far(q, k)) < 100


def only_the_start(q, k):
    return causal_mask(q, k) & (jnp.arange(k.shape[-2]) < 130)


def blocks_of_text(q, k):
    """A few texts in one input, which don't see each other."""
    return jnp.arange(q.shape[-2])[:, None] // 150 == jnp.arange(k.shape[-2]) // 150


def one_far_token(q, k):
    return window_mask(q, k, 100).at[:, 0].set(True)


def with_gaps(q, k):
    return (far(q, k) >= 0) & (far(q, k) % 3 == 0)


def sees_nothing(q, k):
    return far(q, k) > 0


def depends_on_q(q, k):
    return window_mask(q, k, 50) | (q[0, 0, :, :1] > 2)


def per_head(q, k):
    """Every head sees further back than the one before."""
    back = 40 * (1 + jnp.arange(q.shape[1]))[:, None, None]
    return (far(q, k) >= 0) & (far(q, k) < back)


MASKS = {
    f.__name__.replace("_", " "): f
    for f in (both_sides, only_the_start, blocks_of_text, one_far_token, with_gaps)
}
LEFT_ALONE = {f.__name__.replace("_", " "): f for f in (sees_nothing, depends_on_q, per_head)}


# ---- ways to write attention


def hidden_the_other_way(q, k, v, mask):
    return jax.nn.softmax(jnp.where(~mask(q, k), -jnp.inf, scores_of(q, k)), axis=-1) @ v


def added(q, k, v, mask):
    return jax.nn.softmax(scores_of(q, k) + jnp.where(mask(q, k), 0, -jnp.inf), axis=-1) @ v


def given(q, k, v, mask):
    return builtin(q, k, v, mask=mask(q, k))


def a_large_number(q, k, v, mask):
    """Hides with a very small number in place of minus infinity, as some models do."""
    return jax.nn.softmax(jnp.where(mask(q, k), scores_of(q, k), -1e4), axis=-1) @ v


def with_einsum(q, k, v, mask):
    scores = jnp.einsum("bhqd,bhkd->bhqk", q, k) / q.shape[-1] ** 0.5
    weights = jax.nn.softmax(jnp.where(mask(q, k), scores, -jnp.inf), axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", weights, v)


def by_hand(q, k, v, mask):
    """The softmax written out, without taking the largest score off first."""
    x = jnp.exp(jnp.where(mask(q, k), scores_of(q, k), -jnp.inf))
    return x / x.sum(-1, keepdims=True) @ v


def switched_off(q, k, v, mask):
    """Like attention with a sigmoid: what is hidden counts as 0."""
    return (jax.nn.sigmoid(scores_of(q, k) - 4) * mask(q, k)) @ v


WRITTEN = [
    hidden,
    hidden_the_other_way,
    added,
    given,
    a_large_number,
    with_einsum,
    by_hand,
]
WRITTEN += [switched_off]


def reads_the_weights(q, k, v):
    """Somebody else needs the weights too."""
    weights = jax.nn.softmax(jnp.where(causal_mask(q, k), scores_of(q, k), -jnp.inf), axis=-1)
    return weights @ v, weights.max(-1)


def reads_the_scores(q, k, v):
    scores = scores_of(q, k)
    weights = jax.nn.softmax(jnp.where(causal_mask(q, k), scores, -jnp.inf), axis=-1)
    return weights @ v, scores.sum(-1)


def over_the_queries(q, k, v):
    """A softmax over the wrong side. With as many queries as keys it looks almost the same."""
    x = jnp.where(causal_mask(q, k), scores_of(q, k), -jnp.inf)
    x = jnp.exp(x - x.max(-2, keepdims=True))
    return x / x.sum(-2, keepdims=True) @ v


def other_largest(q, k, v):
    """Takes off the largest of another row, which no softmax does."""
    x = jnp.where(causal_mask(q, k), scores_of(q, k), -jnp.inf)
    x = jnp.exp(x - x.max(-1)[..., None, :])
    return x / x.sum(-1, keepdims=True) @ v


def two_in_a_row(q, k, v):
    x = programs.causal(q, k, v) * 0.5 + q
    return programs.sliding_window(x, k, v) + x


def scaled(q, k, v, by):
    scores = jnp.where(window_mask(q, k, 100), q @ k.mT * by, -jnp.inf)
    return jax.nn.softmax(scores, axis=-1) @ v


def two_answers(q, k, v):
    return {"a": programs.causal(q, k, v), "b": (v.sum(-1), q)}


def a_table(q, k, v):
    """A table of numbers in the program itself, which has to come through unchanged."""
    table = jnp.asarray(np.random.default_rng(0).normal(size=(v.shape[-1], 40)), v.dtype)
    return programs.causal(q, k, v) @ table


OTHERS = [
    reads_the_weights,
    reads_the_scores,
    over_the_queries,
    other_largest,
    two_answers,
]
OTHERS += [a_table, *(partial(scaled, by=x) for x in (0.3, 0.0, -0.1))]


# ---- masks that come in from outside, and mixed ways of writing


def from_outside(q, k, v, mask, way):
    return way(q, k, v, lambda *_: mask)


def mask_first(mask, q, k, v):
    return hidden_the_other_way(q, k, v, lambda *_: mask)


def up_to_a_length(q, k, v, length):
    return hidden_the_other_way(q, k, v, lambda q, k: jnp.arange(k.shape[-2]) < length)


def einsum_then_at(q, k, v):
    scores = jnp.einsum("bhqd,bhkd->bhqk", q, k) * q.shape[-1] ** -0.5
    return jax.nn.softmax(jnp.where(causal_mask(q, k), scores, -jnp.inf), axis=-1) @ v


def at_then_einsum(q, k, v):
    scores = jnp.where(window_mask(q, k, 100), scores_of(q, k), -jnp.inf)
    return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(scores, axis=-1), v)


def more(x):
    """32 bits, or 64 where the exact answer is worked out"""
    return jnp.promote_types(x.dtype, jnp.float32)


def scores_in_32_bits(q, k, v):
    scores = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=more(q)) * 0.1
    weights = jax.nn.softmax(jnp.where(causal_mask(q, k), scores, -jnp.inf), axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", weights.astype(v.dtype), v)


def all_in_32_bits(q, k, v):
    scores = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=more(q)) * 0.1
    weights = jax.nn.softmax(jnp.where(causal_mask(q, k), scores, -jnp.inf), axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", weights, v, preferred_element_type=more(q))


def infinities(q, k, v):
    """Infinity in v where some tokens see it and where others don't."""
    v = v.at[:, :, 0, 0].set(jnp.inf).at[:, :, v.shape[2] // 2, 1].set(-jnp.inf)
    return programs.causal(q, k, v.at[:, :, -1, :2].set(jnp.inf))


MIXED = [einsum_then_at, at_then_einsum, scores_in_32_bits, all_in_32_bits, infinities]
UNEVEN = [
    (3, 2, 64, 64),
    (1, 2, 64, 48),
    (2, 1, 48, 80),
    (2, 3, 250, 101),
    (1, 2, 101, 250),
]


def name_of(fn):
    return f"{fn.func.__name__} {fn.keywords}" if isinstance(fn, partial) else fn.__name__


def random_program(seed):
    """A kind of attention, sizes, numbers and a mask, all picked by the seed."""
    pick = random.Random(seed)
    batch, heads = pick.choice([1, 1, 2, 3]), pick.choice([1, 2, 4, 6])
    sizes = [16, 64, 128, 256, 320, 512, pick.randint(1, 700), pick.randint(1, 700)]
    queries, keys = pick.choice(sizes), pick.choice(sizes)
    if pick.random() < 0.6:
        keys = queries
    dim = pick.choice([16, 32, 48, 64, 128, pick.randint(1, 100)])
    wide = pick.choice([dim, dim, pick.choice([16, 64, 100])])  # numbers per value
    kind = pick.choice(["normal", "normal", *KINDS])
    dtype = pick.choice([programs.FLOAT, programs.FLOAT, *FLOATS])
    if pick.random() < 0.8:
        way, name = (
            pick.choice(WRITTEN),
            pick.choice(list(MASKS) * 2 + list(LEFT_ALONE)),
        )
        fn, text = (
            partial(way, mask=(MASKS | LEFT_ALONE)[name]),
            f"{way.__name__}, {name}",
        )
    else:
        fn = pick.choice([programs.normal, programs.sigmoid, programs.causal, *OTHERS])
        text = name_of(fn)
    if getattr(fn, "func", None) is given:
        wide = dim  # JAX's own function takes no other size
    if fn is other_largest:
        keys = queries
    shapes = [
        (batch, heads, queries, dim),
        (batch, heads, keys, dim),
        (batch, heads, keys, wide),
    ]
    make = lambda draw: tensors(shapes, kind, [seed, draw], dtype)  # noqa: E731
    text += f", queries {shapes[0]}, keys {shapes[1]}, values {wide}, {dtype}, {kind}"
    return text, fn, make, kind in BIG


def everything(suite, randoms=40, seed=0):
    """Yields (name, function, a function that makes its inputs, is rounding noisy)."""

    def check(name, fn, shapes, kind="normal", dtype=programs.FLOAT):
        return name, fn, lambda draw: tensors(shapes, kind, draw, dtype), kind in BIG

    for name, (fn, shapes) in suite.items():
        for dtype in FLOATS if fn in SMALL_ONES else [programs.FLOAT]:
            yield check(f"{name}, {dtype}", fn, shapes, dtype=dtype)
    for name, (fn, shapes) in programs.EDGES.items():
        for kind in KINDS:
            yield check(f"{name}, {kind}", fn, shapes, kind)
    full = programs.qkv(600, 2, 32)
    for way in WRITTEN:
        for name, mask in (MASKS | LEFT_ALONE).items():
            for kind in ("normal", "infinity in k"):
                text = f"{way.__name__}, mask: {name}, {kind}"
                yield check(text, partial(way, mask=mask), full, kind)
    for fn in (programs.causal, programs.sliding_window, programs.sliding_window_given):
        for dtype in FLOATS:
            for kind in KINDS:
                yield check(f"{fn.__name__}, {dtype}, {kind}", fn, full, kind, dtype)
    for fn in OTHERS:
        yield check(name_of(fn), fn, full)
    for dtype in FLOATS:
        for kind in BIG:
            fn = partial(by_hand, mask=causal_mask)
            yield check(f"by_hand, {dtype}, {kind}", fn, full, kind, dtype)
    yield check("two_in_a_row", two_in_a_row, full)
    for batch in (1, 2):
        for fn in MIXED:
            for dtype in FLOATS:
                shapes = [(batch, *s[1:]) for s in full]
                yield check(f"{fn.__name__}, batch {batch}, {dtype}", fn, shapes, dtype=dtype)
    for name, fn, make in given_masks(full):
        yield name, fn, make, False
    for batch, heads, queries, keys in UNEVEN:
        shapes = [(batch, heads, queries, 32)] + [(batch, heads, keys, 32)] * 2
        size = f"{batch} x {heads} heads, {queries} queries, {keys} keys"
        for way in WRITTEN:
            for name in ("both sides", "blocks of text"):
                fn = partial(way, mask=MASKS[name])
                yield check(f"{way.__name__}, {name}, {size}", fn, shapes)
    for tokens in (127, 128, 129, 255, 256, 257, 512, 1000, 1025):
        for fn in (programs.sliding_window, programs.causal):
            yield check(f"{fn.__name__}, {tokens} tokens", fn, programs.qkv(tokens, 2, 48))
    for i in range(seed, seed + randoms):
        text, *rest = random_program(i)
        yield f"random program {i} ({text})", *rest


def given_masks(shapes):
    def make(draw, first=False, lead=()):
        args = tensors(shapes, seed=draw)
        mask = jnp.asarray(window_mask(*args[:2], 100)).reshape(*lead, 600, 600)
        return [mask, *args] if first else [*args, mask]

    for way in WRITTEN:
        for lead in ((), (1, 1)):
            text = f"{way.__name__}, the mask is an input with {2 + len(lead)} dimensions"
            yield text, partial(from_outside, way=way), partial(make, lead=lead)
    yield "mask_first", mask_first, partial(make, first=True)
    for length in (600, 200):
        number = jnp.asarray(length)
        yield (
            f"up_to_a_length {length}",
            up_to_a_length,
            lambda draw, number=number: [*tensors(shapes, seed=draw), number],
        )


SMALL_ONES = {fn for fn, _ in programs.SMALL.values()}


def suite_of(held_out=False):
    if held_out:
        return importlib.import_module("held_out").HELD_OUT
    full = {f"{name} (full size)": x for name, x in programs.PRACTICE.items()}
    return programs.SMALL | full


def run_from(folder, held_out, randoms, seed, part, of):
    passes = compiler.saved(folder) if folder else compiler.saved()
    checks = everything(suite_of(held_out), randoms, seed)
    yield from one_part(checks, lambda fn, make, noisy: compare(fn, make, passes, noisy), part, of)
    for name, count in used.items():
        print(f"USED   {name} in {count} checks")


in_parallel = partial(parts.in_parallel, __file__)


if __name__ == "__main__":
    command_line(__doc__, run_from, f"{programs.CHIP} with JAX")
