"""Round uneven sizes up to a multiple of 16, so the fast ways to multiply matrices fit.

Matrix units and lanes work on tiles of 16 numbers. If a prompt has 1,001 tokens, the tiles don't
fit, and tinygrad falls back to plain loops that are 10 to 20 times slower. So we copy the inputs
into slightly larger tables, with zeros at the end, multiply those, and drop the extra answers.
The copies are cheap next to the multiplying.

Zeros don't change a sum. In softmax they would, so there the extra keys get a score of -inf, which
is a weight of 0. The scores themselves never need a copy: they are simply worked out larger.
"""

from functools import cache
from pathlib import Path

from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.dtype import dtypes
from tinygrad.helpers import all_int, prod, round_up
from tinygrad.uop.ops import AxisType, GroupOp, Ops, UOp

from compiler import load

CHIPS = ["CL", "CUDA"]
one_kernel = load(Path(__file__).with_name("one_kernel.py"))
filled = one_kernel.filled
INF = float("inf")


def graph(tensors):
    @cache
    def copy(x, shape):
        """x in a larger table of its own, with zeros at the end."""
        if x.shape == shape:
            return x
        if turned(x):  # keep neighbours in memory next to each other
            return copy(x.transpose(-1, -2), (*shape[:-2], shape[-1], shape[-2])).transpose(-1, -2)
        return x.pad_to(shape) if x.device is None else stored(x.pad_to(shape))

    def larger(x, shape):
        """x with extra rows and columns. The extra columns are 0."""
        if (scores := scores_of(x)) is not None:
            allowed = UOp.const(True)
            if scores.op is Ops.WHERE and filled(scores.src[2]) == -INF:
                allowed, scores, _ = scores.src
            allowed = larger_mask(allowed, x.shape, shape)
            if (scores := larger_scores(scores, x.shape, shape)) is not None:
                weights = allowed.where(scores, -INF).softmax(-1)
                # tinygrad has already dropped these marks from the rest of the program
                detached = {u: u.src[0] for u in weights.toposort() if u.op is Ops.DETACH}
                return weights.substitute(detached)
        return copy(x, shape)

    def larger_mask(x, old, shape):
        """The same mask, with the extra columns masked."""
        x, at = x._broadcast_to(old), one_kernel.new_ranges(old)
        known = one_kernel.value(x, at, None, {})
        if known is None or any(u.op is Ops.INDEX or u in at[:-2] for u in known.toposort()):
            return copy(x, shape)
        if not known.ranges:  # no mask, so nothing to skip
            return x.pad_to(shape)
        # Its formula also works for the larger table, and still tells which blocks are masked.
        rows, columns = UOp.arange(shape[-2]).unsqueeze(-1), UOp.arange(shape[-1])
        return known.substitute({at[-2]: rows, at[-1]: columns}) & (columns < old[-1])

    def larger_scores(x, old, shape):
        """The same steps, number by number, on a larger product. The extra numbers don't matter."""
        if (number := filled(x)) is not None:
            return UOp.const(number, x.dtype)
        if x.shape == old and (found := product(x)):
            return multiply(*found, shape)
        if not has_product(x):
            return copy(x._broadcast_to(old), shape)
        if x.op not in GroupOp.Elementwise:
            return None
        src = [larger_scores(s, old, shape) for s in x.src]
        return None if None in src else x.replace(src=tuple(src))

    def multiply(left, right, shape):
        along = tiled(left.shape[-1])
        left = larger(left, (*left.shape[:-2], shape[-2], along))
        right = larger(right, (*right.shape[:-2], shape[-1], along))
        return left @ right.transpose(-1, -2)

    new = {}
    for u in tensors.toposort():
        if found := product(u):
            sizes = *u.shape[-2:], found[0].shape[-1]
            even = [tiled(n) for n in sizes]
            if scores_of(found[0]) is None and not any(n % 8 for n in sizes):
                continue  # tinygrad's own plans can manage with 8
            # A single query, or a few numbers, would become a lot more work.
            if prod(sizes) < prod(even) <= 1.25 * prod(sizes):
                answer = multiply(*found, (*u.shape[:-2], *even[:2]))
                new[u] = stored(answer).shrink_to(u.shape)
    return tensors.substitute(new) if new else None


def tiled(n):
    """Long sizes that don't fit go up to 32, since some passes walk over pairs of tiles."""
    return n if n % 16 == 0 else round_up(n, 32 if n > 256 else 16)


def stored(x):
    """x in a table of its own."""
    place = UOp.alloc(x.shape, x.dtype, device=x.device)
    return place.after(place.store(x))


def product(u):
    """If u is left @ right.T: left and right."""
    total = u.src[0] if u.op is Ops.CAST and u.dtype is dtypes.half else u
    if total.op is not Ops.REDUCE or total.arg != (Ops.ADD, 1) or len(u.shape) < 2:
        return None
    wide = total.src[0]
    if wide.op is not Ops.PERMUTE or wide.marg != (len(u.shape), *range(len(u.shape))):
        return None
    times = wide.src[0].src[0] if wide.src[0].op is Ops.CAST else wide.src[0]
    if times.op is not Ops.MUL or times.dtype is not u.dtype:
        return None
    left, right = times.src
    if not all_int(u.shape + left.shape):
        return None  # a size that is only known when the program runs can't be rounded up now
    if left.shape[-2] != 1 or right.shape[-3] != 1:
        return None
    return unwrap(left.squeeze(-2)), unwrap(right.squeeze(-3))


def unwrap(x):
    """Drop reshapes that cancel out."""
    best = x
    while x.op is Ops.RESHAPE:
        x = x.src[0]
        best = x if x.shape == best.shape else best
    return best


def scores_of(x):
    """The scores, if x is a softmax over the scores of a matrix multiply."""
    scores = one_kernel.softmax(x)
    return scores if scores is not None and has_product(scores) else None


def has_product(x):
    return any(product(u) for u in x.toposort() if u.op in (Ops.CAST, Ops.REDUCE))


def turned(x):
    """Are neighbours in a column of x next to each other in memory, and not those in a row?"""
    at = one_kernel.new_ranges(x.shape)
    place = one_kernel.follow(x, at)[1]
    return bool(place) and at[-2] in place[-1].ranges


def plan(k):
    """A loop over an odd number of things, like filling a mask, gets 1 lane per team. Use 32."""
    if len(k.rngs) != 1 or k.reduceops or k.rngs[0].src[0].divides(4) is not None:
        return False
    if k.rngs[0].src[0].op is not Ops.CONST or k.rngs[0].vmax < 4096:
        return False
    k.apply_opt(Opt(OptOps.PADTO, 0, 32))  # the extra steps do nothing
    k.apply_opt(Opt(OptOps.SPLIT, 0, (32, AxisType.LOCAL)))
    return True
