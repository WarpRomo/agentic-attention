"""Give a sigmoid to the NPU as one operation, instead of about five.

tinygrad writes sigmoid(x) as 1 / (1 + 2 ** (x * -1.44)), because kernels only know simple steps. On
a chip that runs whole operations, each of those steps goes over all the numbers again. Intel's
compiler has a sigmoid of its own, which goes over them once. Gates in language models use many.

It has to run after passes that look for the plain steps, so its name comes late in the alphabet.
"""

from math import log, prod

from tinygrad import dtypes
from tinygrad.helpers import all_int
from tinygrad.uop.ops import Ops, UOp

CHIPS = ["NPU"]


def graph(tensors):
    new = {}
    for u in tensors.toposort():
        src = tuple(new.get(s, s) for s in u.src)
        same = u if src == u.src else u.replace(src=src)
        x = inside(same)
        new[u] = same if x is None else sigmoid(x)
    return None if new[tensors] is tensors else new[tensors]


def number(u):
    """The value of a number in the code, or None."""
    while u.op is Ops.CAST:
        u = u.src[0]
    return float(u.arg) if u.op is Ops.CONST else None


def inside(u):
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


def sigmoid(x):
    flat = x.reshape(prod(x.shape[:-1]), x.shape[-1])
    return UOp(Ops.NATIVE, src=(flat, flat), arg=("sigmoid",)).reshape(x.shape)
