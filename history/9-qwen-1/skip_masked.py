"""Don't work out blocks of scores that a mask throws away.

With a causal mask half of the scores become -inf, and with a sliding window nearly all of them. By
default they are multiplied out anyway, read again for softmax's maximum and sum, and their weights,
all 0, are multiplied with v. This pass works out from the mask's own formula whether a whole block
of numbers is masked. If so, the loop over that block runs zero times.

One catch: a masked number still counts if it meets an infinity or NaN, because 0 * inf is NaN. So
we look through v, the rows' maximums and their sums first. If one is odd, nothing is skipped.
"""

from dataclasses import replace
from functools import reduce
from pathlib import Path

from tinygrad.dtype import dtypes
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import AxisType, GroupOp, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import symbolic

from compiler import load

CHIPS = ["CL"]
NEEDS = ["neighbours", "intel_matmul"]  # they cut up the loops, and this pass shortens them
neighbours, matmul, one_kernel = (
    load(Path(__file__).with_name(f"{name}.py"))
    for name in ("neighbours", "intel_matmul", "one_kernel")
)
filled = one_kernel.filled
INF = float("inf")

# Write a sum of loops out in full, so each loop has its own term.
spread = PatternMatcher(
    [
        ((UPat.var("x") + UPat.var("y")) * UPat.cvar("c"), lambda x, y, c: x * c + y * c),
        (
            UPat(Ops.CAST, dtypes.ints, src=(UPat.var("x", dtypes.ints + (dtypes.weakint,)),)),
            lambda x: x,
        ),
    ]
)


def note(x, needed):
    """Remember which numbers of x are needed. The division never reaches the finished code."""
    return UOp(Ops.FDIV, src=(x, needed.cast(x.dtype)), arg="masked")


def notes(ast):
    return [u for u in ast.toposort() if u.op is Ops.FDIV and u.arg == "masked"]


def graph(tensors):
    """Later the scores are read from memory and the mask is out of sight, so write it down now."""
    new = {}
    for u in tensors.toposort():
        if u.op is Ops.WHERE and filled(u.src[2]) == -INF:
            # Tensor.ones is a table in memory. Use the number instead, unless a part was changed.
            tables = {x: filled(x) for x in u.src[0].toposort() if x.op is Ops.AFTER}
            if None in tables.values():
                continue
            known = {x: x.const_like(n) for x, n in tables.items()}
            new[u] = u.replace(src=(u.src[0].substitute(known), *u.src[1:]))
    tensors, new = tensors.substitute(new), {}
    for u in tensors.toposort():
        if u.op is Ops.REDUCE and len(u.src) == 1:
            if (needed := mask(u.src[0], u.arg[0] is Ops.MAX)) is not None:
                new[u] = u.replace(src=(note(u.src[0], needed),))
    return tensors.substitute(new)


def mask(u, is_inf, others=()):
    """Follow exp(masked scores + a) * b * v down to the mask: which numbers are needed?

    is_inf: masked numbers are -inf here, and not 0 yet. others: what they are combined with.
    """
    if u.op is Ops.WHERE and is_inf and filled(u.src[2]) == -INF:
        # Only a mask that compares positions can rule out a whole block ahead of time.
        compares = (c for c in u.src[0].toposort() if c.op is Ops.CMPLT)
        if not any(dtypes.is_int(c.src[0].dtype) for c in compares):
            return None
        needed = u.src[0]._broadcast_to(u.shape)
        if not others:
            return needed
        odd = [x.isfinite().logical_not().any(-1).contiguous().any().contiguous() for x in others]
        # One table for all of them: tinygrad splits a kernel that reads too many.
        return needed | reduce(UOp.bitwise_or, odd).contiguous()._broadcast_to(u.shape)
    if u.op in GroupOp.Movement:
        needed = mask(u.src[0], is_inf, others)
        return None if needed is None else u.replace(src=(needed, *u.src[1:]))
    if u.op is Ops.CAST or (u.op is Ops.EXP2 and not is_inf):
        return mask(u.src[0], is_inf or u.op is Ops.EXP2, others)
    if u.op is Ops.MUL and is_inf:  # only a positive factor keeps -inf as it is
        return mask(u.src[0], True, others) if (filled(u.src[1]) or 0) > 0 else None
    if u.op is Ops.MUL or (u.op is Ops.ADD and is_inf):
        for x, other in (u.src, u.src[::-1]):
            # Looking through it is only cheap for one number per row, or what is in memory anyway.
            seen = other if other.shape[-1:] == (1,) else unmoved(other)
            if seen is other or seen.has_buffer_identity(after_ok=True):
                if (needed := mask(x, is_inf, (*others, seen))) is not None:
                    return needed._broadcast_to(u.shape)
    return None


def unmoved(u):
    while u.op in GroupOp.Movement and u.op is not Ops.PAD and not u.has_buffer_identity():
        u = u.src[0]
    return u


def plan(k):
    """Let another pass cut up the loops, then add the skipping."""
    for u in notes(k.ast):
        x, needed = u.src[0], possible(u.src[1], True, set())
        # Put the note with the scores, inside the last exp, if there is one.
        inside = next((e.src[0] for e in reversed(x.toposort()) if e.op is Ops.EXP2), x)
        k.ast = k.ast.substitute({u: x.substitute({inside: note(inside, needed)}, walk=True)})
    return (neighbours.plan(k) or matmul.plan(k)) and skip(k)


def skip(k):
    total = k.reduceops[0]
    loop = next((r for r in total.src[1:] if r.axis_type is AxisType.WEAK and r.vmax > 0), None)
    if loop is None:
        return False
    # Lanes stay together, so they skip a block only if none of them needs it.
    block = {r for r in k.rngs if r.axis_type in (AxisType.UPCAST, AxisType.WARP)}
    for u in k.ast.toposort():
        # The whole sum is thrown away
        if u.op is Ops.WHERE and total in u.src[1].backward_slice:
            if total not in k.ast.substitute({u: u.src[2]}).backward_slice:
                return shorten(k, loop, possible(u.src[0], True, block))
    if len(found := notes(total)) != 1 or loop.src[0].divides(2) is None:
        return False
    # Some numbers in the sum are thrown away. Walk over pairs of blocks: an inner loop does both,
    # or nothing.
    pair = loop.replace(src=(loop.src[0].divides(2),), arg=(AxisType.WEAK, next(k.opt_range)))
    inner = UOp.range(2, next(k.opt_range), AxisType.WEAK, dtype=loop.dtype)
    x, needed = found[0].src
    needed = possible(needed.substitute({loop: pair * 2 + inner}), True, block | {inner})
    body = total.src[0].substitute({found[0]: x}).substitute({loop: pair * 2 + inner})
    steps = [r for r in total.src[1:] if r is not loop]
    k.ast = k.ast.substitute({total: total.replace(src=(body, pair, inner, *steps))})
    return shorten(k, inner, needed)


def shorten(k, loop, needed):
    """Run this loop zero times where it isn't needed."""
    needed = needed.simplify()
    k.ast = k.ast.substitute({loop: loop.replace(src=(needed.where(loop.src[0], 0),))})
    return needed.op is not Ops.CONST


def possible(u, want, block):
    """Could u be `want` anywhere in the block? Says yes when it can't tell."""
    if u.op is Ops.CAST:
        return possible(u.src[0], want, block)
    if u.op in (Ops.AND, Ops.OR):
        a, b = (possible(s, want, block) for s in u.src)
        return a & b if (u.op is Ops.AND) == want else a | b
    if (
        u.op in (Ops.CMPNE, Ops.CMPEQ)
        and u.src[1].op is Ops.CONST
        and u.src[0].dtype is dtypes.bool
    ):
        same = u.src[1].val == (u.op is Ops.CMPEQ)
        return possible(u.src[0], want == same, block)
    if u.op is Ops.WHERE and u.dtype is dtypes.bool:
        c, a, b = u.src
        return possible((c & a) | (c.logical_not() & b), want, block)
    if any(i.op is Ops.INDEX and i.ranges for i in u.toposort()):
        return UOp.const(True)  # what is in memory isn't known yet
    if not any(r in block for r in u.ranges):
        return u if want else u.logical_not()
    if u.op is Ops.CMPLT and dtypes.is_int(u.src[0].dtype):
        # a < b is possible if the smallest a and the largest b allow it. "Not a < b" is b < a + 1.
        a, b = u.src if want else (u.src[1], u.src[0] + 1)
        low, high = edge(a, block, "vmin"), edge(b, block, "vmax")
        if low is not None and high is not None:
            return low < high
    return UOp.const(True)


def edge(u, block, side):
    """The smallest or largest value a sum takes in the block, as a formula of the other loops."""
    steps = list(graph_rewrite(u, symbolic + spread).split_uop(Ops.ADD))
    inside = [s for s in steps if any(r in block for r in s.ranges)]
    if any(r not in block for s in inside for r in s.ranges):
        return None
    return UOp.usum(*(s.const_like(getattr(s, side)) if s in inside else s for s in steps))


def code(sink, chip):
    """Drop the notes, now that the loops are cut up."""
    before, sink = sink, sink.substitute({u: u.src[0] for u in notes(sink)})
    lengths = [u.src[0] for u in sink.toposort() if u.op is Ops.RANGE]
    if any(u.op is Ops.LOAD for n in lengths for u in n.toposort()):
        # tinygrad counts a kernel's operations for its statistics, and crashes on a loop whose
        # length is read from memory. So we leave the count empty.
        sink = sink.replace(arg=replace(sink.arg, estimates=Estimates()))
    return None if sink is before else sink
