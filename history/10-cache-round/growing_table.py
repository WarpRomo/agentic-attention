"""Multiply with a table that is only partly filled, like the keys and values remembered so far.

How many rows are filled is only known when the program runs. `intel_matmul` needs a number that
divides by 16, so tinygrad gave every score a team of its own, and read each key again for every new
token. Here that length is rounded up to a multiple of 16, and the work is cut up the same way as in
`intel_matmul`: 16 lanes prepare numbers for each other, and up to 16 rows share what is read.

- Scores (q @ k.T): every lane takes its own key. The extra keys repeat the last one and aren't saved.
- Answers (weights @ v): every lane takes its own column. The extra steps of the sum read the last
  row again, so never past the end, and then count as 0.
"""

from pathlib import Path

from tinygrad.dtype import dtypes
from tinygrad.uop.ops import AxisType, Ops, UOp

from compiler import load

CHIPS = ["CL"]
NEEDS = ["growing_length"]  # it makes clear which loop reads what
matmul, share_reads = (
    load(Path(__file__).with_name(f"{name}.py")) for name in ("intel_matmul", "share_reads")
)
LANES, reads, terms, varies = matmul.LANES, matmul.reads, matmul.terms, share_reads.varies


def plan(k):
    if len(k.reduceops) != 1 or k.reduceops[0].arg[0] is not Ops.ADD:
        return False
    total, outputs = k.reduceops[0], [r for r in k.rngs if r not in k.reduce_ranges]
    growing = [r for r in k.rngs if varies(r)]
    product, along = matmul.factors(total), total.src[1]
    if len(total.src) != 2 or len(growing) != 1 or growing[0].src[0].vmin < 1:
        return False
    if product.op is not Ops.MUL or product.dtype not in dtypes.floats:
        return False
    if any(r.axis_type is not AxisType.GLOBAL for r in outputs):
        return False
    scores = growing[0] is not along
    if scores and (along.src[0].divides(LANES) is None or not share_reads.can_round_up(k, outputs)):
        return False
    for column in growing if scores else [r for r in outputs if r.src[0].divides(LANES) is not None]:
        left, right = (reads(side, along) for side in matmul.split(total, column))
        in_order = all(along in terms(u.src[1]) for u in left)
        if left and right and in_order:
            if all((along if scores else column) in terms(u.src[1]) for u in right):
                break
    else:
        return False

    # Rows that only the left side has can share every read from the right side.
    rows, room = {}, 16
    alone = [r for r in outputs if r is not column and not any(r in u.ranges for u in right)]
    for r in sorted(alone, key=lambda r: -r.vmax):
        n = next((n for n in (16, 8, 4, 2) if n <= room and r.src[0].divides(n) is not None), 1)
        if n > 1:
            rows[r], room = n, room // n
    if scores:
        column = share_reads.rounded_up(k, column)
    else:
        along = longer_sum(k, total, product, along)
    matmul.cut(k, along, column, rows)
    return True


def longer_sum(k, total, product, along):
    """Round the length of the sum up to a multiple of 16. The extra steps add nothing."""
    size = along.src[0]
    longer = along.replace(src=((size + (LANES - 1)) // LANES * LANES,))
    real = longer < size
    place = real.where(longer, size - 1)

    def guarded(u):
        if u.op is Ops.MUL:
            return guarded(u.src[0]) * guarded(u.src[1])
        if along not in u.ranges:
            return u
        # Both sides become 0, because 0 * infinity is NaN. With a plain 0, tinygrad would make the
        # read itself depend on the condition, and then it can't be a block read. So it's -0.
        return real.where(u.substitute({along: place}), UOp.const(-0.0, u.dtype))

    k.ast = k.ast.substitute(
        {total: total.replace(src=(guarded(product).cast(total.dtype), longer))}
    )
    return longer
