"""In a matrix multiply, prepare the numbers all lanes need together, then hand them out.

Each of the 16 lanes takes its own output column, so all of them need the same numbers from a row
of the left matrix. By default those are fetched and converted one at a time, which takes about as
long as the multiplying. Here lane n prepares number n (reads it, widens it, even does softmax's
exp), so 16 are ready in one step. A broadcast then lets every lane use each one from its register.
Doing 16 rows together also means a number read from the right matrix is used 16 times.
"""

from pathlib import Path

from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, Ops, UOp

from compiler import load

CHIPS = ["CL"]
block_reads = load(Path(__file__).with_name("block_reads.py"))
LANES, terms = block_reads.LANES, block_reads.terms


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
        if rows and right and all(along in terms(u.src[1]) for u in left):
            if all(column in terms(u.src[1]) or along in terms(u.src[1]) for u in right):
                best = all(column in terms(u.src[1]) for u in right), outputs.index(column)
                choices.append((best, column, rows[-1]))
    if not choices:
        return False
    _, column, row = max(choices, key=lambda c: c[0])
    cut(k, along, column, {row: 8 if row.src[0].divides(16) is None else 16})
    return True


def cut(k, along, column, rows):
    """Each lane takes a column and prepares one number of the sum. rows: how many at once."""
    lane = UOp.range(LANES, -1, AxisType.WARP)
    k.shift_to(column, LANES, AxisType.LOCAL, input_new_rng=lane)
    for row, n in rows.items():
        k.shift_to(row, n, AxisType.UPCAST)
    _, step = k.shift_to(along, LANES, AxisType.UPCAST)
    total = k.reduceops[0]
    product = hand_out(factors(total), lane, step, total.dtype)
    k.ast = k.ast.substitute({total: total.replace(src=(product, *total.src[1:]))})


def hand_out(u, lane, step, dtype):
    """The same product, but each lane prepares one number of the parts that all lanes need.

    The order stays the same. With three factors, another order can be too large halfway."""
    if u.op is Ops.MUL and lane in u.ranges:
        return hand_out(u.src[0], lane, step, dtype) * hand_out(u.src[1], lane, step, dtype)
    u = widened(u, dtype)
    if lane in u.ranges or step not in u.ranges:
        return u
    # The marked FDIV is a placeholder for "take this from lane number `step`".
    return UOp(Ops.FDIV, src=(u.substitute({step: lane}), step), arg="broadcast")


def widened(u, dtype):
    return widened(u.src[0], dtype) * widened(u.src[1], dtype) if u.op is Ops.MUL else u.cast(dtype)


def factors(total):
    """What is summed, before it was made 32 bits."""
    product = total.src[0]
    half = product.op is Ops.CAST and product.src[0].dtype is dtypes.half
    return product.src[0] if half else product


def split(total, column):
    """Take the sum's left * right apart, in 32 bits. Only `right` depends on the column."""
    product, sides = factors(total), ([], [])
    for factor in product.split_uop(Ops.MUL) if product.dtype in dtypes.floats else ():
        sides[column in factor.ranges].append(factor.cast(total.dtype))
    return [UOp.uprod(*side) if side else UOp.const(1.0) for side in sides]


def reads(u, along):
    found = [x for x in u.toposort() if x.op is Ops.INDEX and along in x.ranges]
    return [x for x in found if x.addrspace is AddrSpace.GLOBAL]


def code(sink, chip):
    """Swap the placeholders for the real thing. It gets its own line, which every lane runs."""

    def call(value, n):
        text = f"sub_group_broadcast({{0}}, {n.simplify().val})"
        return UOp.native(text, dtype=value.dtype, fmt=True).call(value)

    marked = [u for u in sink.toposort() if u.op is Ops.FDIV and u.arg == "broadcast"]
    return sink.substitute({u: call(*u.src) for u in marked}, name="broadcast") if marked else None


render = block_reads.render  # it also makes sure that exactly 16 lanes run together
