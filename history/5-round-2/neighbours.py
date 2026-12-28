"""Let neighbouring lanes take neighbouring numbers.

A GPU runs lanes in teams (16 on Intel, 32 on NVIDIA) and memory hands out whole lines of
neighbouring numbers. By default tinygrad gives every lane its own row to sum, so the lanes read
from places far apart and use a small piece of each line. Here a team stands side by side:

- Summing along a row: the team shares the row, then joins its partial sums.
- Summing down columns: each lane takes its own columns, and a few teams split the length.

Either way one step reads whole lines, once. The same goes for a maximum instead of a sum.
"""

from tinygrad.uop.ops import AxisType, Ops, UOp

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
    # In a matrix multiply, several outputs share what is read. Other plans reuse that better.
    if any(r not in i.ranges for r in outputs for i in reads):
        return False

    def fits(axis, size):
        in_order = all(axis in i.split_uop(Ops.ADD) for i in reads)
        return in_order and axis.src[0].divides(size) is not None

    team = LANES[chip] * STEP
    if outputs and fits(along, team) and along.vmax + 1 >= 2 * team:
        side_by_side(k, along, chip)
        if outputs[-1].src[0].divides(4) is not None:  # 4 rows per group: fewer groups to start
            k.shift_to(outputs[-1], 4, AxisType.LOCAL)
        return True
    across = next((r for r in outputs if fits(r, team)), None)
    teams = next((t for t in (16, 8, 4, 2) if along.src[0].divides(t * STEP) is not None), None)
    if across is None or teams is None:
        return False
    side_by_side(k, across, chip)
    rest, _ = k.shift_to(along, STEP, AxisType.UPCAST)
    k.shift_to(rest, teams, AxisType.LOCAL)
    return True


def side_by_side(k, axis, chip):
    if chip == "CL":  # lanes take single neighbours, which Intel's block reads need
        lane = UOp.range(LANES[chip], -1, AxisType.WARP)
        rest, _ = k.shift_to(axis, LANES[chip], AxisType.LOCAL, input_new_rng=lane)
        k.shift_to(rest, STEP, AxisType.UPCAST)
    else:  # a lane takes 4 neighbours in one read
        rest, _ = k.shift_to(axis, STEP, AxisType.UPCAST)
        k.shift_to(rest, LANES[chip], AxisType.LOCAL)
