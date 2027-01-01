"""Multiply 32-bit numbers with a 16-bit matrix on the matrix units, without losing precision.

NVIDIA's matrix units are much faster than plain loops, but only take 16-bit numbers. In the layers
of a language model the weights have 16 bits and the other side has 32. So here each 32-bit number
is written as a sum of two 16-bit ones: the number rounded, and what the rounding left out. The
matrix units multiply both with the weights and add them up in 32 bits. That keeps about 22 bits,
and the additions themselves lose about as much. Two fast multiplies still beat one slow one.

16 bits can't hold large or tiny numbers, so each token is first scaled by its own largest number.
If an answer still isn't finite (an infinity or NaN somewhere), it is worked out again in 32 bits.

A team of 32 lanes takes up to 32 tokens and 64 rows at once, so everything read is used often. With
few tokens that isn't possible, and plain loops are faster. So those are left to `share_reads`.
"""

from functools import reduce
from math import prod

from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import round_up
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import KernelInfo, Ops, UOp

CHIPS = ["CUDA"]
PAIR = (0, 1)
TILE = 16  # rows, and numbers per row, of one matrix instruction. It does 8 tokens.
TOP = 2.0**15  # the largest number of a token becomes this. 16 bits go up to 65504
TINY = 1e-30  # so that a token of only zeros isn't divided by 0
FEW = 64  # with fewer tokens than this, plain loops are faster
BUSY = 128  # teams that are enough to keep the chip busy


def early(ast, chip):
    if not any(t.dims == (8, 16, 16) for t in chip.tensor_cores):
        return None
    loops = [u for u in ast.toposort() if u.op is Ops.RANGE]
    sums = [u for u in ast.toposort() if u.op is Ops.REDUCE]
    if len(ast.src) != 1 or ast.src[0].op is not Ops.END or len(sums) != 1:
        return None
    if sums[0].arg != (Ops.ADD, 0) or len(sums[0].src) != 2 or sums[0].dtype is not dtypes.float:
        return None
    store, along = ast.src[0].src[0], sums[0].src[1]
    if store.op is not Ops.STORE or store.src[0].op is not Ops.INDEX or along.op is not Ops.RANGE:
        return None
    if any(r.src[0].op is not Ops.CONST for r in loops) or (along.vmax + 1) % TILE:
        return None
    if {*ast.src[0].src[1:], along} != set(loops) or along.vmax + 1 < 4 * TILE:
        return None
    if (found := sides(sums[0].src[0], along)) is None:
        return None
    x, w = found
    rows = [r for r in w.ranges if r not in x.ranges and (r.vmax + 1) % TILE == 0]
    tokens = [r for r in x.ranges if r not in w.ranges and r.vmax + 1 >= FEW]
    if not rows or not tokens:
        return None
    row, token = (max(rs, key=lambda r: r.vmax) for rs in (rows, tokens))

    # How many tiles of 8 tokens a team takes: more is better, unless that adds many empty tokens.
    size = token.vmax + 1
    wide = min((4, 3, 2, 1), key=lambda n: round_up(size, 8 * n) * (1 + 0.3 / n))
    if (padded := round_up(size, 8 * wide)) > 1.3 * size:
        return None
    if padded != size:  # tinygrad makes sure the extra tokens are never read or written
        k = Scheduler(ast, chip)
        token = k.apply_opt(Opt(OptOps.PADTO, k.rngs.index(token), 8 * wide))
        ast = k.ast
    return kernel(ast, along, row, token, wide)


def sides(product, along):
    """The 32-bit side and the 16-bit matrix of a product, or None if it is something else."""
    factors = list(product.split_uop(Ops.MUL))
    wide = [f for f in factors if f.op is Ops.CAST and f.src[0].dtype is dtypes.half]
    wide = [f for f in wide if f.src[0].op is Ops.INDEX and along in f.ranges]
    if product.dtype is not dtypes.float or len(factors) < 2 or not wide:
        return None
    w = max(wide, key=lambda f: prod(r.vmax + 1 for r in f.ranges))
    reads = [u for u in product.toposort() if u.op is Ops.INDEX and along in u.ranges]
    if any(along not in u.src[1].get_idx().simplify().split_uop(Ops.ADD) for u in reads):
        return None  # neighbours along the sum have to be neighbours in memory
    factors.remove(w)  # only once: in a square, both sides are the same
    return factors[0].uprod(*factors[1:]), w.src[0]


def kernel(ast, along, row, token, wide):
    end = ast.src[0]
    place, value = end.src[0].src
    total = next(u for u in value.toposort() if u.op is Ops.REDUCE)
    product = total.src[0].src[1] if total.src[0].op is Ops.WHERE else total.src[0]
    x, w = sides(product, along)
    outer = [r for r in end.src[1:] if r is not row and r is not token]
    steps, across = (along.vmax + 1) // TILE, (token.vmax + 1) // (8 * wide)
    tiles, rest = (row.vmax + 1) // TILE, across * prod(r.vmax + 1 for r in outer)
    tall = next(n for n in (4, 2, 1) if n == 1 or tiles % n == 0 and tiles // n * rest >= BUSY)

    # Teams that share weights are next to each other, so they find them in the chip's own memory.
    team, lane, where = UOp.special(tiles // tall * rest, "gidx0"), UOp.special(32, "lidx0"), {}
    first_token, left = team % across * wide, team // across
    first_row, left = left % (tiles // tall) * tall, left // (tiles // tall)
    for r in reversed(outer):
        where[r], left = left % (r.vmax + 1), left // (r.vmax + 1)
    # A matrix instruction deals its tile out over 8 rows of 4 lanes.
    four, eight = lane % 4, lane // 4

    def number(c, i, at):
        """Of the 32-bit side: number `at` of token i in tile c."""
        return x.substitute({**where, token: (first_token + c) * 8 + i, along: at})

    def row_at(r, m):
        return (first_row + r) * TILE + eight + 8 * m

    def weight(r, m, at):
        return w.substitute({**where, row: row_at(r, m), along: at}).load()

    def registers(slot, *shape):
        return UOp.placeholder(shape, dtypes.float, slot, addrspace=AddrSpace.REG)

    # First find the largest number of each token. 4 lanes look at one token together.
    look, top = UOp.range(steps, 0), registers(1, wide)
    top_now, finds = top.after(top.store(0.0), look), []
    for c in range(wide):
        mine = [number(c, eight, look * TILE + four * 4 + i) for i in range(4)]
        sizes = [n.maximum(-n) for n in mine]
        finds.append(top[c].store(reduce(UOp.maximum, sizes, top_now[c].load())))
    seen = top.after(UOp.group(*finds).end(look))
    desk = UOp.placeholder((wide * 32,), dtypes.float, 3, addrspace=AddrSpace.LOCAL)
    put = [desk.index(lane + c * 32).store(seen[c].load()) for c in range(wide)]
    desk = desk.after(UOp.group(*put).barrier())

    def largest(c, i):
        all4 = [desk.index(i * 4 + n + c * 32).load() for n in range(4)]
        return reduce(UOp.maximum, all4).maximum(TINY)

    # Then multiply. Each number is split in two, and both halves are added to the same total.
    step, sums = UOp.range(steps, 1), registers(0, tall * wide, 4)
    sums_now, halves, stores = sums.after(sums.store(0.0), step), [], []
    at = step * TILE + four * 4
    for c in range(wide):
        scale = largest(c, eight).reciprocal() * TOP
        scaled = [number(c, eight, at + i) * scale for i in range(4)]
        rounded = [n.cast(dtypes.half) for n in scaled]
        left_out = [
            (n - r.cast(dtypes.float)).cast(dtypes.half)
            for n, r in zip(scaled, rounded, strict=True)
        ]
        halves.append((UOp.stack(*rounded), UOp.stack(*left_out)))
    for r in range(tall):
        spots = [(m, at + a + 2 * b) for b in PAIR for m in PAIR for a in PAIR]
        weights = UOp.stack(*(weight(r, *spot) for spot in spots))
        for c in range(wide):
            now = sums_now[r * wide + c].load()
            for half in halves[c]:
                now = UOp.wmma(weights, half, now, (8, 16, 16), 32)
            stores.append(sums[r * wide + c].store(now))
    sums = sums.after(UOp.group(*stores).end(step))

    # Each lane now has 2 rows by 2 tokens of every tile. Undo the scaling.
    spots = [(r, c, m, a) for r in range(tall) for c in range(wide) for m in PAIR for a in PAIR]
    answers = [
        sums[r * wide + c, a + 2 * m].load() * (largest(c, four * 2 + a) * (1 / TOP))
        for r, c, m, a in spots
    ]
    # If one isn't finite, this loop does them again in 32 bits. Otherwise it runs zero times.
    fine = UOp.usum(*(n * n for n in answers)) < float("inf")
    exact, again = registers(2, len(spots)), UOp.range(fine.where(UOp.const(0), along.vmax + 1), 2)
    begin = UOp.group(*(exact[i].store(fine.where(n, 0.0)) for i, n in enumerate(answers)))
    exact_now, adds = exact.after(begin, again), []
    for i, (r, c, m, a) in enumerate(spots):
        one = number(c, four * 2 + a, again) * weight(r, m, again).cast(dtypes.float)
        adds.append(exact[i].store(exact_now[i].load() + one))
    exact = exact.after(UOp.group(*adds).end(again))

    # What else the kernel did with the sum stays the same.
    found = UOp.param(99, dtypes.float, name="found", addrspace=AddrSpace.ALU)
    value, writes = value.substitute({total: found}), []
    for i, (r, c, m, a) in enumerate(spots):
        spot = {**where, row: row_at(r, m), token: (first_token + c) * 8 + four * 2 + a}
        answer = value.substitute({**spot, found: exact[i].load()})
        writes.append(place.substitute(spot).store(answer))
    # tinygrad can't count the steps of a loop whose length isn't known, so the count stays empty.
    info = KernelInfo("two_halves", optimized=True, estimates=Estimates())
    return UOp.group(*writes).sink(arg=info)
