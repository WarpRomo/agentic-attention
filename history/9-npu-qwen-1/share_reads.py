"""Multiply with a matrix in full precision, and read every number of it only once.

Matrix units only take 16-bit numbers. When one side has 32 bits, like in the layers of a language
model, tinygrad uses plain loops: every lane reads its own few rows, and reads them again for every
token. So most of the time goes into waiting for memory. Here:

- Lanes stand side by side along a row, so together they read whole lines of memory.
- A lane keeps what it read, and uses it for a few rows and up to 16 tokens at once. The matrix is
  too big for the chip's own memory, so more tokens at once means fetching it fewer times.
- With many rows, 8 lanes share a row and join their sums. With few rows there would be too few
  teams to keep the memory busy, so then all 32 lanes share one.
- The number of rows can be a variable, like the keys a language model remembers so far. Then it is
  rounded up to a multiple of 16. The extra rows repeat the last one and are never written.
- Products are added to the total one by one. Each is then a single multiply-and-add instruction,
  where total + (a + b + c + d) takes one more.
- A kernel can have several sums of the same length. They then share one loop.
"""

from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import prod, round_up
from tinygrad.uop.ops import AxisType, Ops

CHIPS = ["CUDA"]
STEP = 4  # neighbouring numbers one lane takes at a time
BUSY = 256  # teams of 32 lanes that are enough to keep the memory busy
ROUND = 16  # rows of a team: 4 per lane, and 4 groups of 8 lanes


def plan(k):
    if not k.reduceops or not one_loop(k):
        return False
    along = next(iter(k.reduce_ranges))
    outputs = [r for r in k.rngs if r is not along]
    products = [s.src[0].src[0] if s.src[0].op is Ops.CAST else s.src[0] for s in k.reduceops]
    if any(p.dtype is not dtypes.float for p in products) or along.src[0].op is not Ops.CONST:
        return False
    growing = any(varies(r) for r in outputs)
    if growing and (len(products) > 1 or products[0].op is not Ops.MUL):
        return False
    if growing and not can_round_up(k, outputs):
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
        if varies(axis):
            return k.shift_to(rounded_up(k, axis), sizes[0], AxisType.UPCAST)[0], sizes[0]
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
        many = prod(r.vmax + 1 for r in outputs) // (4 * at_once * 16) >= BUSY
        at_once *= several(longest(tokens), (16, 8, 4, 2) if many else (8, 4, 2))[1]
    teams = prod(r.vmax + 1 for r in outputs) // (4 * at_once)
    short = len(products) > 1 and along.vmax + 1 < 2 * 32 * STEP
    lanes = 8 if (teams >= BUSY or growing or short) and row.src[0].divides(4) is not None else 32
    least = lanes * STEP * (1 if growing else 2)
    if along.src[0].divides(lanes * STEP) is None or along.vmax + 1 < least:
        return False
    rest, _ = k.shift_to(along, STEP, AxisType.UPCAST)
    k.shift_to(rest, lanes, AxisType.LOCAL)
    if lanes == 8:
        k.shift_to(row, 4, AxisType.LOCAL)
    # A GPU counts teams in 3 directions, so tinygrad multiplies the last loops if there are more. It
    # can't launch a kernel when one of those varies, so a loop that varies goes first.
    teams = [r for r in k.rngs if r.axis_type is AxisType.GLOBAL]
    last = next((r for r in reversed(teams) if varies(r)), None)
    if last is not None and last is not teams[0]:
        k.apply_opt(Opt(OptOps.SWAP, k.rngs.index(last), k.rngs.index(teams[0])))
    return True


def code(sink, chip):
    new = {}
    for u in sink.toposort():
        if u.op is not Ops.STORE or u.src[0].addrspace is not AddrSpace.REG:
            continue
        value = u.src[1]
        if value.op is not Ops.ADD or value.dtype is not dtypes.float:
            continue
        terms = list(value.split_uop(Ops.ADD))
        products = [t for t in terms if t.op is Ops.MUL]
        total = [t for t in terms if t.op is Ops.LOAD]
        if len(total) == 1 and len(products) == len(terms) - 1:
            one_by_one = total[0].usum(*products)
            if one_by_one is not value:
                new[value] = one_by_one
    return sink.substitute(new, name="add one by one") if new else None


def one_loop(k):
    """Let all sums use the same loop, if they are equally long and don't need each other."""
    sums = k.reduceops
    if any(len(s.src) != 2 or s.src[1].op is not Ops.RANGE for s in sums):
        return False
    first, *others = dict.fromkeys(s.src[1] for s in sums)
    if others:
        if any(r.src != first.src or r.axis_type is not first.axis_type for r in others):
            return False
        if any(a in b.backward_slice for a in sums for b in sums):
            return False
        k.ast = k.ast.substitute({r: first for r in others})
    return True


def varies(axis):
    return axis.src[0].op is not Ops.CONST


def can_round_up(k, outputs):
    """Is everything a plain store into a table, and is there always at least one row?"""
    stores = [end.src[0] for end in k.ast.src if end.op is Ops.END]
    plain = all(s.op is Ops.STORE and s.src[0].op is Ops.INDEX for s in stores)
    sizes = [r.src[0] for r in outputs if varies(r)]
    return plain and len(stores) == len(k.ast.src) and all(s.vmin > 0 for s in sizes)


def rounded_up(k, axis):
    """Make a loop of variable length a multiple of ROUND long, and return it."""
    size = axis.src[0]
    longer = axis.replace(src=((size + (ROUND - 1)) // ROUND * ROUND,))
    real = longer < size
    ends = []
    for end in k.ast.src:
        place, value, *others = end.src[0].src
        table, index = place.src
        spot = index.get_idx().substitute({axis: longer})
        allowed = index.get_valid().substitute({axis: longer}) & real
        # Past the end we work out the last row again, so we never read outside a table.
        value = value.substitute({axis: real.where(longer, size - 1)})
        store = end.src[0].replace(src=(table.index(spot.valid(allowed)), value, *others))
        ends.append(end.replace(src=(store, *(longer if r is axis else r for r in end.src[1:]))))
    k.ast = k.ast.replace(src=tuple(ends))
    return longer
