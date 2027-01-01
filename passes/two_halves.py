"""Multiply 32-bit numbers with a 16-bit matrix on the matrix units, without losing precision.

NVIDIA's matrix units are much faster than plain loops, but only take 16-bit numbers. In the layers
of a language model the weights have 16 bits and the other side has 32. So here each 32-bit number
is written as a sum of two 16-bit ones: the number rounded, and what the rounding left out. The
matrix units multiply both with the weights and add them up in 32 bits. That keeps about 22 bits,
and the additions themselves lose about as much. Two fast multiplies still beat one slow one.

16 bits can't hold large or tiny numbers, so each token is first scaled. A look at 64 numbers picks
one of the smallest (not the very smallest, which can be tiny by chance) and makes it about 1. Large
numbers must not decide: next to them the others would round to 0, and the weights may skip the
large ones. What the rounding left out is stored 4096 times larger, with a total of its own, so
small numbers keep their digits too.

Some numbers still are too large or too small for that. The first round leaves them out. If a team
has any, it does another round on the matrix units with everything scaled down, for the large ones,
and maybe one with everything scaled up, for the small ones. That is much faster than plain loops.
Only if an answer isn't finite in the end, it is worked out again in 32 bits. The very large numbers
keep fewer digits, about 14 bits or more. That shows if they cancel each other out.

A team of 32 lanes takes up to 32 tokens and 64 rows at once, so everything read is used often.
With few tokens that isn't possible, and plain loops are faster. So those are left to `share_reads`.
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
LOOKS = 4  # tiles of a token we look at to choose its scale, spread over its length
TINY = 1e-30  # so that a token of only zeros isn't divided by 0
SMALL, LARGE = 2.0**-23, 2.0**15  # scaled numbers between these keep at least 14 bits in two halves
FINER = 2.0**12  # what rounding leaves out is at most 8, so it still fits when it's this much larger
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
    return without(product, w), w.src[0]


def without(product, w):
    """The product with factor w left out once (in a square, both are the same). The others keep
    their order: x * (a * b) can fit in 32 bits where (x * a) * b is infinite."""
    left, right = product.src
    if w in (left, right):
        return left if right is w else right
    if w in left.split_uop(Ops.MUL):
        return without(left, w) * right
    return left * without(right, w)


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

    # First find a small but common size for each token. 4 lanes look at one token together. Each
    # finds the second smallest of its 16 numbers that aren't 0, and the smallest of those 4 counts.
    look, low = UOp.range(LOOKS, 0), registers(1, wide, 2)
    low_now, finds = low.after(low.store(float("inf")), look), []
    for c in range(wide):
        first, second = (low_now[c, n].load() for n in PAIR)
        for i in range(4):
            n = number(c, eight, look * (steps // LOOKS) * TILE + four * 4 + i)
            size = n.maximum(-n)
            size = (size > 0).where(size, float("inf"))
            first, second = first.minimum(size), second.minimum(first.maximum(size))
        finds += [low[c, 0].store(first), low[c, 1].store(second)]
    seen = low.after(UOp.group(*finds).end(look))
    # After that come two questions: did any lane leave out a large number, or a small one?
    ask = wide * 32
    desk = UOp.placeholder((ask + 2 + 32,), dtypes.float, 3, addrspace=AddrSpace.LOCAL)
    put = [desk.index(lane + c * 32).store(seen[c, 1].load()) for c in range(wide)]
    put += [desk.index(UOp.const(ask + n)).store(0.0) for n in PAIR]
    desk = desk.after(UOp.group(*put).barrier())

    def size_of(c, i):
        all4 = [desk.index(i * 4 + n + c * 32).load() for n in range(4)]
        size = reduce(UOp.minimum, all4)
        return (size < float("inf")).where(size, TINY).maximum(TINY)

    sums, odd = registers(0, 2 * tall * wide, 4), registers(4, 1)

    def multiply(step, begin, fit):
        """All steps on the matrix units. `fit` makes numbers fit in 16 bits."""
        sums_now, halves, stores = sums.after(begin, step), [], []
        at = step * TILE + four * 4
        for c in range(wide):
            scale = size_of(c, eight).reciprocal()
            scaled = [fit(n, n * scale) for n in (number(c, eight, at + i) for i in range(4))]
            rounded = [n.cast(dtypes.half) for n in scaled]
            left_out = [
                ((n - r.cast(dtypes.float)) * FINER).cast(dtypes.half)
                for n, r in zip(scaled, rounded, strict=True)
            ]
            halves.append((UOp.stack(*rounded), UOp.stack(*left_out)))
        for r in range(tall):
            spots = [(m, at + a + 2 * b) for b in PAIR for m in PAIR for a in PAIR]
            weights = UOp.stack(*(weight(r, *spot) for spot in spots))
            for c in range(wide):
                for n, half in enumerate(halves[c]):
                    spot = (r * wide + c) * 2 + n
                    now = UOp.wmma(weights, half, sums_now[spot].load(), (8, 16, 16), 32)
                    stores.append(sums[spot].store(now))
        return stores

    # Each lane ends up with 2 rows by 2 tokens of every tile.
    spots = [(r, c, m, a) for r in range(tall) for c in range(wide) for m in PAIR for a in PAIR]

    def answers(done, undo=1.0):
        """The totals, without the scaling."""
        found, done = [], sums.after(done)
        for r, c, m, a in spots:
            large, small = (done[(r * wide + c) * 2 + n, a + 2 * m].load() for n in PAIR)
            found.append((large + small * (1 / FINER)) * size_of(c, four * 2 + a) * undo)
        return found

    # The first round takes all numbers that fit, and notes if there are others.
    step, large_ones, small_ones = UOp.range(steps, 1), [], []

    def fits(n, scaled):
        size = scaled.maximum(-scaled)
        large_ones.append((size < LARGE).ne(True))  # NaN too
        small_ones.append(n.ne(0) & (size < SMALL))
        return ((size >= SMALL) & (size < LARGE)).where(scaled, 0.0)

    begin = UOp.group(sums.store(0.0), odd.store(0.0))
    stores = multiply(step, begin, fits)
    note = reduce(UOp.bitwise_or, large_ones).where(1.0, 0.0)
    note = reduce(UOp.bitwise_or, small_ones).where(2.0, note).maximum(odd.after(begin, step)[0].load())
    done = UOp.group(*stores, odd[0].store(note)).end(step)
    exact = registers(2, len(spots))
    first = UOp.group(*(exact[i].store(n) for i, n in enumerate(answers(done))))
    odd = odd.after(done)[0].load()
    spot = (odd > 1).where(ask + 1, (odd > 0).where(ask, ask + 2 + lane))
    said = desk.after(desk.index(spot).store(1.0).barrier())
    large, small = (said.index(UOp.const(ask + n)).load() > 0 for n in PAIR)

    # Another round for the large ones, and then one for the small ones. Often neither is needed.
    part = UOp.range(small.where(UOp.const(2), large.where(UOp.const(1), 0)), 2)
    step, down = UOp.range(steps, 3), part.eq(0)

    def fits_now(n, scaled):
        scaled = scaled * down.where(SMALL / LARGE, LARGE / SMALL)
        size = scaled.maximum(-scaled)
        small = (n.ne(0) & (size < SMALL)).where(float("nan"), scaled)
        return down.where((size < SMALL).where(0.0, scaled), (size >= LARGE).where(0.0, small))

    done = UOp.group(*multiply(step, sums.after(first, part).store(0.0), fits_now)).end(step)
    now, found = exact.after(first, part), answers(done, down.where(LARGE / SMALL, SMALL / LARGE))
    adds = [exact[i].store(now[i].load() + n) for i, n in enumerate(found)]
    exact_now = exact.after(UOp.group(*adds).end(part))

    # If an answer isn't finite, this loop does them again in 32 bits. It also runs zero times.
    found = [exact_now[i].load() for i in range(len(spots))]
    fine = UOp.usum(*(n * n for n in found)) < float("inf")
    again = UOp.range(fine.where(UOp.const(0), along.vmax + 1), 4)
    begin = UOp.group(*(exact[i].store(fine.where(n, 0.0)) for i, n in enumerate(found)))
    exact_now, adds = exact.after(begin, again), []
    for i, (r, c, m, a) in enumerate(spots):
        # Multiply in the kernel's own order. Without the weight, a product can be too large halfway.
        spot = {**where, row: row_at(r, m), token: (first_token + c) * 8 + four * 2 + a}
        one = product.substitute({**spot, along: again})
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
