"""When summing (or taking the max) along rows, let 32 lanes share each row.

An NVIDIA GPU runs 32 lanes together. By default each lane walks its own rows, so one step touches
many cache lines, far apart, and uses 8 bytes of each. If the lanes sit side by side along one
row, one step reads 256 bytes in a row: whole cache lines, each fetched once. The lanes then add up
their 32 partial results in shared memory. Softmax does this twice over all the scores.
"""

from tinygrad.uop.ops import AxisType, Ops

CHIPS = ["CUDA"]
LANES = 32
STEP = 4  # neighbouring numbers one lane reads at once
ROWS = 4  # rows per group, so there are fewer groups to start


def plan(k):
    if len(k.reduceops) != 1 or len(k.reduce_ranges) != 1:
        return False
    along = next(iter(k.reduce_ranges))
    rows = [r for r in k.rngs if r is not along]
    reads = [b for b in k.bufs if along in b.ranges]
    # The row must lie in memory in order, and be long enough to be worth sharing.
    in_order = all(along in b.src[1].get_idx().split_uop(Ops.ADD) for b in reads)
    long_enough = along.vmax + 1 >= 2 * LANES * STEP
    if not reads or not in_order or not long_enough or along.src[0].divides(LANES * STEP) is None:
        return False
    # If a read is the same for several outputs (matrix multiply), other plans reuse it better.
    if any(r not in b.ranges for r in rows for b in reads):
        return False
    if not rows or any(r.axis_type is not AxisType.GLOBAL for r in rows):
        return False
    rest, _ = k.shift_to(along, STEP, AxisType.UPCAST)
    k.shift_to(rest, LANES, AxisType.LOCAL)
    if rows[-1].src[0].divides(ROWS) is not None:
        k.shift_to(rows[-1], ROWS, AxisType.LOCAL)
    return True
