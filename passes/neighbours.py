"""Let neighbouring lanes take neighbouring numbers.

A GPU runs lanes in teams (16 on Intel, 32 on NVIDIA) and memory hands out whole lines of
neighbouring numbers. By default tinygrad gives every lane its own row to sum, so the lanes read
from places far apart and use a small piece of each line. Here a team stands side by side:

- Summing along a row: the team shares the row, then joins its partial sums.
- Summing down columns: each lane takes its own columns, and a few teams split the length.
- Matrix units on NVIDIA: tinygrad cuts their tiles from neighbouring numbers, so a lane gets 1 or 2
  at a time. The order of a sum doesn't matter, so a lane takes 4, one for each of 4 tiles.

Either way one step reads whole lines, once. The same goes for a maximum instead of a sum.

A row can have a length that is only known when the program runs, like the keys a language model
remembers so far. tinygrad then gives it to one lane, which reads number after number. On NVIDIA
the length is rounded up here, so a team can share it too. The extra numbers are never read.
"""

from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
from tinygrad.uop.ops import AxisType, Ops, UOp, identity_element

CHIPS = ["CL", "CUDA"]
LANES = {"CL": 16, "CUDA": 32}
STEP = 4  # neighbouring numbers one lane takes at a time


def plan(k):
    chip = k.ren.target.device
    if len(k.reduceops) != 1 or len(k.reduce_ranges) != 1:
        return False
    along = next(iter(k.reduce_ranges))
    outputs = [r for r in k.rngs if r is not along]
    reads = [b.src[1].get_idx().simplify() for b in k.bufs if along in b.ranges]
    if not reads or any(r.axis_type is not AxisType.GLOBAL for r in outputs):
        return False
    # In a matrix multiply, several outputs share what is read.
    if any(r not in i.ranges for r in outputs for i in reads):
        return chip == "CUDA" and matrix_units(k, along)

    def fits(axis, size):
        in_order = all(axis in i.split_uop(Ops.ADD) for i in reads)
        return in_order and axis.src[0].divides(size) is not None

    team = LANES[chip] * STEP
    if along.src[0].op is not Ops.CONST:
        if chip != "CUDA" or along.vmax + 1 < 2 * team:
            return False
        if any(along not in i.split_uop(Ops.ADD) for i in reads):
            return False
        # Rows start anywhere, so a lane can't read 4 neighbours at once. It takes every 32nd.
        rest, _ = k.shift_to(rounded_up(k, along, team), LANES[chip], AxisType.LOCAL)
        k.shift_to(rest, STEP, AxisType.UPCAST)
        few_groups(k, outputs)
        return True
    if outputs and fits(along, team) and along.vmax + 1 >= 2 * team:
        side_by_side(k, along, chip)
        few_groups(k, outputs)
        return True
    across = next((r for r in outputs if fits(r, team)), None)
    teams = next((t for t in (16, 8, 4, 2) if along.src[0].divides(t * STEP) is not None), None)
    if across is None or teams is None:
        return False
    side_by_side(k, across, chip)
    rest, _ = k.shift_to(along, STEP, AxisType.UPCAST)
    k.shift_to(rest, teams, AxisType.LOCAL)
    return True


def few_groups(k, outputs):
    if outputs and outputs[-1].src[0].divides(4) is not None:  # 4 rows per group: fewer to start
        k.shift_to(outputs[-1], 4, AxisType.LOCAL)


def rounded_up(k, along, size):
    """Round the length of a sum up to a multiple of `size`. Extra steps read and add nothing."""
    length = along.src[0]
    longer = along.replace(src=((length + (size - 1)) // size * size,))
    real, new = along < length, {}
    for b in k.bufs:
        if along in b.src[1].ranges:
            index = b.src[1]
            new[b] = b.replace(src=(b.src[0], index.get_idx().valid(real & index.get_valid())))
    total = k.reduceops[0]
    nothing = UOp.const(identity_element(total.arg[0], total.dtype), total.dtype)
    new[total] = total.replace(src=(real.where(total.src[0], nothing), *total.src[1:]))
    # First the conditions, then the length: `along < length` would otherwise count as always true.
    k.ast = k.ast.substitute(new).substitute({along: longer})
    return longer


def matrix_units(k, along):
    product = k.reduceops[0].src[0]
    product = product.src[0] if product.op is Ops.CAST else product
    if product.op is not Ops.MUL:
        return False
    left, right = product.src
    columns = [r for r in right.ranges if r not in left.ranges]
    if not columns:
        return False
    wide = max(columns, key=lambda r: r.arg), along
    if any(r.src[0].divides(STEP) is None for r in wide):
        return False
    for axis in wide:
        k.shift_to(axis, STEP, AxisType.UPCAST)
    # Tiles don't fit in those 4 neighbours, so the first choice that fits is cut from what is left.
    for choice in range(8):
        try:
            _, row, _ = k.apply_opt(Opt(OptOps.TC, choice, (-1, 0, 1)))
        except KernelOptError:
            continue
        if row.src[0].divides(4) is not None:  # 4 tiles of rows, so each number read is used more
            k.shift_to(row, 4, AxisType.UPCAST)
        return True
    return False


def side_by_side(k, axis, chip):
    if chip == "CL":  # lanes take single neighbours, which Intel's block reads need
        lane = UOp.range(LANES[chip], -1, AxisType.WARP)
        rest, _ = k.shift_to(axis, LANES[chip], AxisType.LOCAL, input_new_rng=lane)
        k.shift_to(rest, STEP, AxisType.UPCAST)
    else:  # a lane takes 4 neighbours in one read
        rest, _ = k.shift_to(axis, STEP, AxisType.UPCAST)
        k.shift_to(rest, LANES[chip], AxisType.LOCAL)
