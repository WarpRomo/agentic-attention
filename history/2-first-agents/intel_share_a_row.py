"""When a loop adds up numbers that sit side by side in memory, let the 16 lanes share that loop.

By default every lane takes a whole row for itself. The 16 lanes then read from 16 far-apart places
at once, on 16 or more memory pages, and big inputs run out of quick address lookups (up to 30x
slower). Here the lanes walk along one row together, each summing every 16th number, so one request
fetches a whole block. At the end one instruction combines the 16 partial sums (or maximums).
"""

from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UOp

CHIPS = ["CL"]
LANES = 16
COMBINE = {Ops.ADD: "sub_group_reduce_add", Ops.MAX: "sub_group_reduce_max"}


def plan(k):
    if len(k.reduceops) != 1:
        return False
    total = k.reduceops[0]
    if total.arg[0] not in COMBINE or total.dtype not in (dtypes.half, dtypes.float):
        return False
    reads = [u for u in total.backward_slice if u.op is Ops.INDEX]
    reads = [u for u in reads if u.addrspace is AddrSpace.GLOBAL]
    axis = next((r for r in total.src[1:] if in_order(r, reads)), None)
    if axis is None:
        return False
    lane = UOp.range(LANES, -1, AxisType.WARP)
    rest, _ = k.shift_to(axis, LANES, AxisType.LOCAL, input_new_rng=lane)
    # Each lane sums its own share. The marked SQRT is a placeholder for "combine the lanes".
    total = k.reduceops[0]
    share = total.replace(src=tuple(s for s in total.src if s is not lane))
    k.ast = k.ast.substitute({total: UOp(Ops.SQRT, src=(share,), arg=COMBINE[total.arg[0]])})
    # Work on 4 rows together if they share a read, and always on 4 neighbouring outputs.
    outputs = [r for r in k.rngs if r.axis_type is AxisType.GLOBAL]
    shared = [r for r in outputs if any(r not in u.ranges for u in reads if axis in u.ranges)]
    for r in dict.fromkeys(shared[-2:] + outputs[-1:]):
        unroll(k, r)
    unroll(k, rest)
    return True


def in_order(axis, reads):
    """Does every read that moves with this loop step through memory one number at a time?"""
    moving = [u.src[1].get_idx().simplify() for u in reads if axis in u.ranges]
    parts = [[p for p in i.split_uop(Ops.ADD) if axis in p.ranges] for i in moving]
    whole = axis.src[0].divides(LANES) is not None and axis.vmax + 1 > LANES
    return whole and parts != [] and all(p == [axis] for p in parts)


def unroll(k, axis):
    for size in (4, 2):
        if axis.src[0].divides(size) is not None:
            return k.shift_to(axis, size, AxisType.UPCAST)


def code(sink, chip):
    """Swap the placeholders for the real thing. All lanes run it, then lane 0 writes the answer."""
    marked = [u for u in sink.toposort() if u.op is Ops.SQRT and u.arg in COMBINE.values()]
    if marked:

        def call(u):
            return UOp.native(u.arg + "({0})", dtype=u.dtype, fmt=True).call(u.src[0])

        return sink.substitute({u: call(u) for u in marked}, name="combine lanes")


def render(chip):
    if chip.__name__ != "OpenCLRenderer":
        return None

    def header(text):
        """Make sure exactly 16 lanes run together, if no other pass asked for that already."""
        if "sub_group_reduce" not in text or "intel_reqd_sub_group_size" in text:
            return text
        lanes = f"__attribute__((intel_reqd_sub_group_size({LANES}))) "
        return text.replace("__kernel void", lanes + "__kernel void", 1)

    return PatternMatcher([]), header
