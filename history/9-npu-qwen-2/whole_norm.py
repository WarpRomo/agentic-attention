"""Find the size of a row in about 9 steps, instead of about 15 that wait for each other.

Language models divide by sqrt(mean(x * x) + tiny) before almost every layer. The NPU has 16 bits,
so squares of small numbers vanish and those of large ones overflow. That's why `npu.py` first
divides the row by its largest number, and multiplies by that again at the end. But it writes abs(x)
as six steps, each waiting for the one before. The NPU's own abs and divide are one step each.

It has to run after `small_changes`, which looks for the plain steps, so its name comes later.
"""

from math import prod

from tinygrad.helpers import all_int
from tinygrad.uop.ops import Ops, UOp

CHIPS = ["NPU"]
# From sqrt(mean(x * x) + tiny) down to x * x
STEPS = [Ops.SQRT, Ops.ADD, Ops.MUL, Ops.RESHAPE, Ops.REDUCE, Ops.PERMUTE, Ops.MUL]


def graph(tensors):
    new = {}
    for u in tensors.toposort():
        src = tuple(new.get(s, s) for s in u.src)
        same = u if src == u.src else u.replace(src=src)
        found = row_and_tiny(same)
        new[u] = size(*found) if found else same
    return None if new[tensors] is tensors else new[tensors]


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


def native(name, like, *reads):
    return UOp(Ops.NATIVE, src=(like, *reads), arg=(name,))


def size(x, tiny):
    rows = x.reshape(prod(x.shape[:-1]), x.shape[-1])
    least = UOp.const(float(tiny) ** 0.5, x.dtype)
    largest = native("abs", rows, rows).max(-1, keepdim=True).maximum(least)
    small, rest = native("divide", rows, rows, largest), native("divide", largest, least, largest)
    found = largest * ((small * small).mean(-1, keepdim=True) + rest * rest).sqrt()
    return found.reshape(*x.shape[:-1], 1)
