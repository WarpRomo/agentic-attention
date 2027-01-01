"""Use the NPU's own sigmoid, abs and divide, instead of chains of small steps.

tinygrad writes sigmoid(x) as 1 / (1 + 2 ** (x * -1.44)), because kernels only know simple steps. On
a chip that runs whole operations, each of those steps goes over all the numbers again. Intel's
compiler has a sigmoid of its own, which goes over them once. Gates in language models use many.

Language models also divide by sqrt(mean(x * x) + tiny) before almost every layer. The NPU has 16
bits, so squares of small numbers vanish and those of large ones overflow. That's why `npu.py` first
divides the row by its largest number, and multiplies by that again at the end. But it writes abs(x)
as six steps, each waiting for the one before. Here the size takes about 9 steps instead of 15.

It has to run after `small_changes`, which looks for the plain steps, so its name comes later.
"""

from math import log, prod

from tinygrad import dtypes
from tinygrad.helpers import all_int
from tinygrad.uop.ops import Ops, UOp

CHIPS = ["NPU"]
# From sqrt(mean(x * x) + tiny) down to x * x
STEPS = [Ops.SQRT, Ops.ADD, Ops.MUL, Ops.RESHAPE, Ops.REDUCE, Ops.PERMUTE, Ops.MUL]


def graph(tensors):
    new = {}
    for u in tensors.toposort():
        src = tuple(new.get(s, s) for s in u.src)
        new[u] = same = u if src == u.src else u.replace(src=src)
        if found := row_and_tiny(same):
            new[u] = size(*found)
        elif (x := inside_sigmoid(same)) is not None:
            flat = x.reshape(prod(x.shape[:-1]), x.shape[-1])
            new[u] = native("sigmoid", flat, flat).reshape(x.shape)
    return None if new[tensors] is tensors else new[tensors]


def native(name, like, *reads):
    return UOp(Ops.NATIVE, src=(like, *reads), arg=(name,))


def number(u):
    """The value of a number in the code, or None."""
    while u.op is Ops.CAST:
        u = u.src[0]
    return float(u.arg) if u.op is Ops.CONST else None


def inside_sigmoid(u):
    """x if u is 1 / (1 + 2 ** (x * -1 / log(2))), or None."""
    if u.op is not Ops.RECIP or u.src[0].op is not Ops.ADD:
        return None
    if u.dtype not in (dtypes.float, dtypes.half) or not u.ndim or not all_int(u.shape):
        return None
    for one, power in (u.src[0].src, u.src[0].src[::-1]):
        if number(one) != 1 or power.op is not Ops.EXP2 or power.src[0].op is not Ops.MUL:
            continue
        for x, scale in (power.src[0].src, power.src[0].src[::-1]):
            c = number(scale)
            if c is not None and abs(c * log(2) + 1) < 1e-6:
                return x if x.dtype == u.dtype and x.shape == u.shape else None
    return None


def row_and_tiny(u):
    """(x, tiny) if u is sqrt(mean(x * x) + tiny) along the last dimension, or None."""
    path = [u]
    for op in STEPS:
        if path[-1].op is not op:
            return None
        path.append(path[-1].src[0])
    x, tiny, share, last = path[7], path[1].src[1], path[2].src[1], path[7].ndim - 1
    fine = (
        path[6].src[1] is x
        and all_int(x.shape)
        and path[4].arg == (Ops.ADD, 1)
        and path[5].marg == (last, *range(last))
        and u.shape == (*x.shape[:-1], 1)
        and (tiny.op is Ops.CONST and tiny.arg > 0)
        and (share.op is Ops.RECIP and share.src[0].op is Ops.CONST)
        and share.src[0].arg == x.shape[-1]
    )
    return (x, tiny.arg) if fine else None


def size(x, tiny):
    rows = x.reshape(prod(x.shape[:-1]), x.shape[-1])
    least = UOp.const(float(tiny) ** 0.5, x.dtype)
    largest = native("abs", rows, rows).max(-1, keepdim=True).maximum(least)
    small, rest = native("divide", rows, rows, largest), native("divide", largest, least, largest)
    found = largest * ((small * small).mean(-1, keepdim=True) + rest * rest).sqrt()
    return found.reshape(*x.shape[:-1], 1)
