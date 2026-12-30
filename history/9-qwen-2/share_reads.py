"""Multiply with a matrix in full precision, and read every number of it only once.

Matrix units only take 16-bit numbers. When one side has 32 bits, like in the layers of a language
model, tinygrad uses plain loops: every lane reads its own few rows, and reads them again for every
token. So most of the time goes into waiting for memory. Here:

- Lanes stand side by side along a row, so together they read whole lines of memory.
- A lane keeps what it read, and uses it for a few rows and a few tokens at once.
- With many rows, 8 lanes share a row and join their sums. With few rows there would be too few
  teams to keep the memory busy, so then all 32 lanes share one.
"""

from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.dtype import dtypes
from tinygrad.helpers import prod, round_up
from tinygrad.uop.ops import AxisType, Ops

CHIPS = ["CUDA"]
STEP = 4  # neighbouring numbers one lane takes at a time
BUSY = 256  # teams of 32 lanes that are enough to keep the memory busy


def plan(k):
    if len(k.reduceops) != 1 or len(k.reduce_ranges) != 1:
        return False
    along = next(iter(k.reduce_ranges))
    outputs = [r for r in k.rngs if r is not along]
    product = k.reduceops[0].src[0]
    product = product.src[0] if product.op is Ops.CAST else product
    if product.dtype is not dtypes.float or any(r.src[0].op is not Ops.CONST for r in k.rngs):
        return False
    reads = [b.src[1].get_idx().simplify() for b in k.bufs if along in b.ranges]
    if not reads or any(along not in i.split_uop(Ops.ADD) for i in reads):
        return False  # neighbours along the sum have to be neighbours in memory
    if any(r.axis_type is not AxisType.GLOBAL for r in outputs):
        return False

    # The largest input is the matrix. Its rows share the other inputs, and `tokens` share it.
    matrix = max(reads, key=lambda i: prod(r.vmax + 1 for r in i.ranges))
    rows = [r for r in outputs if r in matrix.ranges and any(r not in i.ranges for i in reads)]
    tokens = [r for r in outputs if r not in matrix.ranges]
    if not rows:
        return False

    def several(axis, sizes):
        """Let a lane do a few steps of this loop at once. Returns what is left, and how many."""
        size = axis.vmax + 1
        few = next((n for n in sizes if round_up(size, n) <= 1.1 * size), 1)
        if few == 1:
            return axis, 1
        if size % few:  # the extra steps do nothing
            axis = k.apply_opt(Opt(OptOps.PADTO, k.rngs.index(axis), few))
        return k.shift_to(axis, few, AxisType.UPCAST)[0], few

    def longest(axes):
        return max(axes, key=lambda r: r.vmax)

    row, at_once = several(longest(rows), (4, 2))
    if tokens:
        at_once *= several(longest(tokens), (8, 4, 2))[1]
    teams = prod(r.vmax + 1 for r in outputs) // (4 * at_once)
    lanes = 8 if teams >= BUSY and row.src[0].divides(4) is not None else 32
    if along.src[0].divides(lanes * STEP) is None or along.vmax + 1 < 2 * lanes * STEP:
        return False
    rest, _ = k.shift_to(along, STEP, AxisType.UPCAST)
    k.shift_to(rest, lanes, AxisType.LOCAL)
    if lanes == 8:
        k.shift_to(row, 4, AxisType.LOCAL)
    return True
