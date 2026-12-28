"""In a matrix multiply, give each lane numbers that sit next to each other in memory.

NVIDIA's matrix units want an 8 x 16 x 16 tile, dealt out over 32 lanes. tinygrad cuts the tile from
neighbouring numbers, so each lane gets 1 or 2 of them at a time, and every step reads only 32 bytes
of a row. The order of a sum doesn't matter, and neither does which tile an output column is in. So
here one lane takes 4 neighbours, one for each of 4 tiles. The lanes together read whole 128-byte
cache lines, with fewer and wider loads, and each line is fetched once.
"""

from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.uop.ops import AxisType, Ops

CHIPS = ["CUDA"]
COLUMNS, ROWS, STEPS = 8, 16, 16  # the tile: output columns, output rows, numbers summed


def plan(k):
    if len(k.reduceops) != 1 or len(k.reduce_ranges) != 1:
        return False
    product = k.reduceops[0].src[0]
    product = product.src[0] if product.op is Ops.CAST else product
    if product.op is not Ops.MUL:
        return False
    left, right = product.src
    row, column = own_axis(left, right), own_axis(right, left)
    step = next(iter(k.reduce_ranges))
    if row is None or column is None or row.src[0].divides(ROWS) is None:
        return False
    # Split off the neighbours first. The tiles are then cut from what is left, 4 numbers apart.
    column, wide = split(k, column, COLUMNS)
    step, deep = split(k, step, STEPS)
    if wide == 1 or deep == 1:
        return False
    # Ask tinygrad for a matrix unit on exactly these three axes. It numbers the choices.
    for choice in range(16):
        trial = k.copy()
        try:
            axes = trial.apply_opt(Opt(OptOps.TC, choice, (-1, 0, 1)))
        except KernelOptError:
            continue
        if [a.arg for a in axes] == [column.arg, row.arg, step.arg]:
            k.ast, k.opt_range = trial.ast, trial.opt_range
            split(k, axes[1], 1)  # up to 4 tiles of rows, so each number read is used more
            return True
    return False


def own_axis(one, other):
    """The innermost loop that moves through one input and not through the other."""
    return max((r for r in one.ranges if r not in other.ranges), key=lambda r: r.arg, default=None)


def split(k, axis, tile):
    """Unroll 4 (or 2) neighbours along this axis, if whole tiles still fit in what is left."""
    for size in (4, 2):
        if axis.src[0].divides(size * tile) is not None:
            return k.shift_to(axis, size, AxisType.UPCAST)[0], size
    return axis, 1
