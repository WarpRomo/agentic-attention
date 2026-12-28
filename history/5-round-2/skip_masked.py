"""Don't work out blocks of scores that a mask throws away.

With a causal mask half of the scores become -inf, and with a sliding window nearly all of them. By
default they are multiplied out anyway, read again for softmax's maximum and sum, and their weights,
all 0, are multiplied with v. This pass works out from the mask's own formula whether a whole block
of numbers is masked. If so, the loop over that block runs zero times.

One catch: 0 * v is NaN if v holds an infinity or NaN. So we look through v once, and if there is
one, nothing is skipped in the multiply with v. A row whose weights are NaN also stays NaN.
"""

from pathlib import Path

from tinygrad.dtype import dtypes
from tinygrad.uop.ops import AxisType, GroupOp, Ops, UOp

from compiler import load

CHIPS = ["CL"]
neighbours, matmul = (
    load(Path(__file__).with_name(f"{name}.py")) for name in ("neighbours", "intel_matmul")
)
INF = float("inf")


def note(x, needed):
    """Remember which numbers of x are needed. The division never reaches the finished code."""
    return UOp(Ops.FDIV, src=(x, needed.cast(x.dtype)), arg="masked")


def notes(ast):
    return [u for u in ast.toposort() if u.op is Ops.FDIV and u.arg == "masked"]


def graph(tensors):
    """Later the scores are read from memory and the mask is out of sight, so write it down now."""
    new = {}
    for u in tensors.toposort():
        if u.op is Ops.REDUCE and len(u.src) == 1:
            needed = mask(u.src[0], u.arg[0] is Ops.MAX)
            if needed is not None:
                new[u] = u.replace(src=(note(u.src[0], needed),))
    return tensors.substitute(new) if new else None


def mask(u, masked_is_inf, inner=False):
    """Follow exp(masked scores + a) * b * v down to the mask, if masked numbers can be skipped."""
    if u.op is Ops.WHERE:
        # Only a mask that compares positions can rule out a whole block ahead of time.
        compares = any(
            c.op is Ops.CMPLT and dtypes.is_int(c.src[0].dtype) for c in u.src[0].toposort()
        )
        useful = compares and masked_is_inf and filled(u.src[2]) == -INF
        return u.src[0]._broadcast_to(u.shape) if useful else None
    if u.op in GroupOp.Movement:
        needed = mask(u.src[0], masked_is_inf, inner)
        return None if needed is None else u.replace(src=(needed, *u.src[1:]))
    if u.op is Ops.EXP2:
        return mask(u.src[0], True)
    if u.op is Ops.CAST or (u.op is Ops.ADD and masked_is_inf):
        return mask(u.src[0], masked_is_inf, inner)
    if u.op is not Ops.MUL:
        return None
    if masked_is_inf:  # inside the exp only a positive factor keeps -inf as it is
        return mask(u.src[0], True) if (filled(u.src[1]) or 0) > 0 else None
    if inner:  # one factor per row, such as 1 / the row's sum
        return mask(u.src[0], False, True) if u.src[1].shape[-1:] == (1,) else None
    for weights, v in (u.src, u.src[::-1]):
        if (needed := mask(weights, False, True)) is not None:
            while v.op in GroupOp.Movement and not v.has_buffer_identity():
                v = v.src[0]
            if not v.has_buffer_identity(after_ok=True):
                return None
            odd = v.isfinite().logical_not().any(-1).contiguous().any()
            return needed._broadcast_to(u.shape) | odd._broadcast_to(u.shape)
    return None


def filled(u):
    """The number a tensor is filled with, if it is a constant."""
    while u.op in GroupOp.Movement:
        u = u.src[0]
    return u.val if u.op is Ops.CONST else None


def plan(k):
    """Let another pass cut up the loops, then add the skipping."""
    noted = notes(k.ast)
    for u in noted:
        x, needed = u.src
        # What the mask reads from memory isn't known yet, so it may be true.
        reads = [i for i in needed.toposort() if i.op is Ops.INDEX and i.src[1].ranges]
        needed = needed.substitute({i: UOp.const(True) for i in reads})
        new, exps = note(x, needed), [e for e in x.toposort() if e.op is Ops.EXP2]
        if exps:  # put it with the scores, inside the last exp
            new = x.substitute({exps[-1]: exps[-1].replace(src=(note(exps[-1].src[0], needed),))})
        k.ast = k.ast.substitute({u: new})
    if not neighbours.plan(k) and not matmul.plan(k):
        return False
    skipped = skip(k)
    k.ast = k.ast.substitute({u: u.src[0] for u in notes(k.ast)})
    return bool(noted) or skipped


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
                needed = possible(u.src[0], True, block).simplify()
                if needed.op is Ops.CONST:
                    return False
                short = loop.replace(src=(needed.where(loop.src[0], 0),))
                k.ast = k.ast.substitute({loop: short})
                return True
    if len(found := notes(total)) != 1 or loop.src[0].divides(2) is None:
        return False
    # Some numbers in the sum are thrown away. Walk over pairs of blocks: an inner loop does both,
    # or nothing.
    pair = loop.replace(src=(loop.src[0].divides(2),), arg=(AxisType.WEAK, next(k.opt_range)))
    inner = UOp.range(2, next(k.opt_range), AxisType.WEAK, dtype=loop.dtype)
    x, needed = found[0].src
    needed = possible(needed.substitute({loop: pair * 2 + inner}), True, block | {inner}).simplify()
    if needed.op is Ops.CONST:
        return False
    short = inner.replace(src=(needed.where(inner.src[0], 0),))
    body = total.src[0].substitute({found[0]: x}).substitute({loop: pair * 2 + short})
    steps = [r for r in total.src[1:] if r is not loop]
    new = total.replace(src=(body, pair, short, *steps))
    if total.arg[0] is Ops.ADD:
        # What a masked weight would have added: 0, or NaN if its row is NaN.
        shared = (u.src[0] for u in total.toposort() if u.op is Ops.FDIV and u.arg == "broadcast")
        weight = next(shared, total.src[0])
        masked = weight.substitute({i: i.const_like(-INF) for i in matmul.reads(weight, loop)})
        masked = masked.substitute({u: u.src[0] for u in notes(masked)})
        # The only other factor may be v itself, which was looked through.
        inside = {*weight.toposort(), *found[0].src[1].toposort()}
        v = [u for u in total.toposort() if u.op is Ops.INDEX and u not in inside]
        if len(v) > 1 or any(loop not in u.ranges for u in v) or loop in masked.ranges:
            return False
        new = new + masked.cast(total.dtype)
    k.ast = k.ast.substitute({total: new})
    return True


def possible(u, want, block):
    """Could u be `want` anywhere in the block? Says yes when it can't tell."""
    if u.op is Ops.CAST:
        return possible(u.src[0], want, block)
    if u.dtype is dtypes.bool and not any(r in block for r in u.ranges):
        return u if want else u.logical_not()
    if u.op in (Ops.AND, Ops.OR):
        a, b = (possible(s, want, block) for s in u.src)
        return a & b if (u.op is Ops.AND) == want else a | b
    if u.op is Ops.WHERE and u.dtype is dtypes.bool:
        c, a, b = u.src
        yes, no = possible(c, True, block), possible(c, False, block)
        return (yes & possible(a, want, block)) | (no & possible(b, want, block))
    if (
        u.op in (Ops.CMPNE, Ops.CMPEQ)
        and u.src[1].op is Ops.CONST
        and u.src[0].dtype is dtypes.bool
    ):
        same = u.src[1].val == (u.op is Ops.CMPEQ)
        return possible(u.src[0], want == same, block)
    if u.op is Ops.CMPLT and dtypes.is_int(u.src[0].dtype):
        a, b = u.src if want else u.src[::-1]
        # a < b is possible if the smallest a and the largest b allow it. "Not a < b" is b <= a.
        low, high = edge(a, block, "vmin"), edge(b, block, "vmax")
        if low is not None and high is not None:
            return low < high if want else low < high + 1
    return UOp.const(True)


def edge(u, block, side):
    """The smallest or largest value a sum takes in the block, as a formula of the other loops."""
    if not any(r in block for r in u.ranges):
        return u
    if all(r in block for r in u.ranges):
        return u.const_like(getattr(u, side))
    if u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype):
        return edge(u.src[0], block, side)
    if u.op is Ops.MUL and u.src[1].op is Ops.CONST:
        other = "vmax" if side == "vmin" else "vmin"
        part = edge(u.src[0], block, side if u.src[1].val >= 0 else other)
        return None if part is None else part * u.src[1]
    parts = [edge(s, block, side) for s in u.src] if u.op is Ops.ADD else [None]
    return None if None in parts else UOp.usum(*parts)


def code(sink, chip):
    """Drop the notes that weren't needed."""
    marks = {u: u.src[0] for u in notes(sink)}
    return sink.substitute(marks) if marks else None
