"""In a matrix multiply, prepare the numbers all lanes need together, then hand them out.

Each of the 16 lanes takes its own output column, so all of them need the same numbers from a row
of the left matrix. By default those are fetched and converted one at a time, which takes about as
long as the multiplying. Here lane n prepares number n (reads it, widens it, even does softmax's
exp), so 16 are ready in one step. A broadcast then lets every lane use each one from its register.
Doing 16 rows together also means a number read from the right matrix is used 16 times.
"""

from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UOp

CHIPS = ["CL"]
LANES = 16


def plan(k):
    if len(k.reduceops) != 1 or k.reduceops[0].arg[0] is not Ops.ADD:
        return False
    total, outputs = k.reduceops[0], [r for r in k.rngs if r not in k.reduce_ranges]
    along = total.src[1]
    if len(total.src) != 2 or along.src[0].divides(LANES) is None:
        return False
    choices = []
    for column in [r for r in outputs if r.src[0].divides(LANES) is not None]:
        left, right = map(reads, split(total, column), (along, along))
        rows = [r for r in outputs if r.src[0].divides(8) is not None]
        rows = [r for r in rows if any(r in u.ranges for u in left)]
        rows = [r for r in rows if not any(r in u.ranges for u in right)]
        # Read the left matrix in order, and the right one too, along its rows or its columns.
        if rows and right and all(along in terms(u) for u in left):
            if all(column in terms(u) or along in terms(u) for u in right):
                best = all(column in terms(u) for u in right), outputs.index(column)
                choices.append((best, column, rows[-1]))
    if not choices:
        return False
    _, column, row = max(choices, key=lambda c: c[0])
    lane = UOp.range(LANES, -1, AxisType.WARP)
    k.shift_to(column, LANES, AxisType.LOCAL, input_new_rng=lane)
    k.shift_to(row, 8 if row.src[0].divides(16) is None else 16, AxisType.UPCAST)
    _, step = k.shift_to(along, LANES, AxisType.UPCAST)
    total = k.reduceops[0]
    left, right = split(total, lane)
    # The marked FDIV is a placeholder for "take this from lane number `step`".
    left = UOp(Ops.FDIV, src=(left.substitute({step: lane}), step), arg="broadcast")
    k.ast = k.ast.substitute({total: total.replace(src=(left * right, *total.src[1:]))})
    return True


def split(total, column):
    """Take the sum's left * right apart, in 32 bits. Only `right` depends on the column."""
    product, sides = total.src[0], ([], [])
    if product.op is Ops.CAST and product.src[0].dtype is dtypes.half:
        product = product.src[0]
    for factor in product.split_uop(Ops.MUL) if product.dtype in dtypes.floats else ():
        sides[column in factor.ranges].append(factor.cast(total.dtype))
    return [UOp.uprod(*side) if side else UOp.const(1.0) for side in sides]


def reads(u, along):
    found = [x for x in u.toposort() if x.op is Ops.INDEX and along in x.ranges]
    return [x for x in found if x.addrspace is AddrSpace.GLOBAL]


def terms(read):
    return list(read.src[1].get_idx().simplify().split_uop(Ops.ADD))


def code(sink, chip):
    """Swap the placeholders for the real thing. It gets its own line, which every lane runs."""

    def call(value, n):
        text = f"sub_group_broadcast({{0}}, {n.simplify().val})"
        return UOp.native(text, dtype=value.dtype, fmt=True).call(value)

    marked = [u for u in sink.toposort() if u.op is Ops.FDIV and u.arg == "broadcast"]
    return sink.substitute({u: call(*u.src) for u in marked}, name="broadcast") if marked else None


def render(chip):
    def header(text):
        """Make sure exactly 16 lanes run together, if no other pass asked for that already."""
        if "sub_group_broadcast" not in text or "intel_reqd_sub_group_size" in text:
            return text
        lanes = f"__attribute__((intel_reqd_sub_group_size({LANES}))) "
        return text.replace("__kernel void", lanes + "__kernel void", 1)

    return (PatternMatcher([]), header) if chip.__name__ == "OpenCLRenderer" else None
