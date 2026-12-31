"""Do softmax attention in one kernel, so the table of scores never goes to memory.

By default the scores are written to memory, read for the maximum, read for the sum, and read again
to mix the values. That is far more traffic than the queries, keys and values themselves. Here a
team of 32 lanes takes 16 queries and walks along the keys, 16 at a time: it works out a block of
scores, turns them into weights and mixes the values straight away, all in registers.

Softmax needs each row's maximum, which isn't known until the end. So we use the largest score so
far, and when a larger one turns up, we scale down what was summed already: exp(a - b) fixes it.
Conveniently, matrix units hand out a block of scores just as the next multiply wants its input.

A mask often hides whole blocks of scores. Their weights are 0, so they change nothing, and the
mask's formula tells which blocks those are. The loop over such a block runs zero times. One catch:
0 times infinity is NaN. So a small table notes where v has odd numbers, and those blocks still run.
"""

from functools import reduce
from math import e, log2, prod

from tinygrad import Device
from tinygrad.codegen.indexing import apply_movement_op
from tinygrad.codegen.rangeify import (
    broadcast_ranges,
    new_ranges,
    pm_add_ranges,
    pm_convert_index_to_where,
    pm_push_ranges,
)
from tinygrad.codegen.simplify import pm_reduce_simplify
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import all_int
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import GroupOp, KernelInfo, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import symbolic

CHIPS = ["CUDA"]

bare = PatternMatcher([(UPat(Ops.INDEX, src=(UPat.var("x"),)), lambda x: x)])
PAIR = (0, 1)
TILE = 16  # queries, keys and numbers per matrix instruction. It makes 8 columns.

# Write a sum of loops out in full, so each loop has its own term.
spread = PatternMatcher(
    [
        ((UPat.var("x") + UPat.var("y")) * UPat.cvar("c"), lambda x, y, c: x * c + y * c),
        (
            UPat(Ops.CAST, dtypes.ints, src=(UPat.var("x", dtypes.ints + (dtypes.weakint,)),)),
            lambda x: x,
        ),
    ]
)


def graph(tensors):
    if not any(
        t.dims == (8, 16, 16) for t in Device.renderer_for(Device.DEFAULT, False).tensor_cores
    ):
        return None
    everything = tensors.toposort()
    found = {u: a for u in everything if u.op is Ops.CAST and (a := attention(u))}
    new = {}
    for u in everything:
        # Write straight into the place the answer goes, unless an input lives there.
        if u.op is Ops.AFTER and len(u.src) == 2 and u.src[1].op is Ops.STORE:
            place, answer = u.src[1].src
            if answer in found and u.src[0] not in answer.backward_slice:
                new[u] = u.src[0].after(run(place, found.pop(answer)).src[1])
    new |= {u: run(UOp.alloc(u.shape, u.dtype, device=u.device), a) for u, a in found.items()}
    return tensors.substitute(new) if new else None


def run(out, found):
    inputs = [x for x, _ in found["reads"]]
    if skip := skipping(found):
        inputs.append(skip["odd"])
    return out.custom_kernel(*inputs, fxn=lambda *b: kernel(found, skip, *b))[0]


# Recognise softmax(some function of q @ k) @ v, and note where each number is read.


def attention(u):
    row = new_ranges(u.shape)
    if len(row) < 2 or not (mix := product(u, row)):
        return None
    (weights, at), (v, v_at), key = mix
    if moving(*row, key) or (scores := softmax(weights)) is None or at[-1] is not key:
        return None
    query, column = row[-2:]
    score, pairs = UOp.param(99, dtypes.float, name="score", addrspace=AddrSpace.ALU), {}
    change = value(scores, at, score.cast(dtypes.half), pairs)
    if change is None or len(pairs) != 1:
        return None
    (((q, q_at), (k, k_at), number),) = pairs.values()
    reads = [(q, q_at), (k, k_at), (v, v_at)]
    reads += [(u.src[0], ()) for u in change.toposort() if u.op is Ops.INDEX]
    loops = {"query": query, "key": key, "number": number, "column": column}
    if moving(change, *loops.values(), *q_at, *k_at, *v_at):
        return None
    # Each input may only move with its own loops, and all sizes must fit whole tiles.
    apart = [(q_at, (key, column)), (k_at, (query, column)), (v_at, (query, number))]
    if any(r in UOp.sink(*i).ranges for i, rs in apart for r in rs):
        return None
    size = {name: r.vmax + 1 for name, r in loops.items()}
    if any(size[n] % TILE for n in size) or size["number"] + size["column"] > 256:
        return None
    return dict(reads=reads, loops=loops, size=size, outer=row[:-2], score=score, change=change)


def moving(*parts):
    """Is a length or position only known when the program runs? `vmax` is just its limit."""
    # What happened to a table before we read it doesn't matter.
    seen = UOp.sink(*parts).toposort(gate=lambda u: u.op is not Ops.AFTER)
    return any(u.is_variable for u in seen)


def follow(x, at):
    """Look through reshapes, transposes and repeats: which number of what is x[at]?"""
    while x.op in GroupOp.Movement and x.op is not Ops.PAD and not x.has_buffer_identity():
        at = apply_movement_op(x.op, x.src[0].shape, x.marg, at)
        x = x.src[0]
    return x, tuple(i.simplify() for i in at)


def product(x, at):
    """If x is a matrix multiply in half precision: its two inputs, and the loop it sums over."""
    if x.op is not Ops.CAST or x.dtype is not dtypes.half or x.src[0].op is not Ops.REDUCE:
        return None
    if x.src[0].arg != (Ops.ADD, 1) or len(x.src[0].src) != 1:
        return None
    step = new_ranges(x.src[0].src[0].shape[:1])[0]
    wide, at = follow(x.src[0].src[0], (step, *at))
    times = wide.src[0] if wide.op is Ops.CAST else wide
    if times.op is not Ops.MUL or times.dtype is not dtypes.half:
        return None
    return *(follow(s, broadcast_ranges(times, s, at)) for s in times.src), step


def softmax(x):
    """The scores, if x is their softmax: build it again from the scores, and see if it's equal."""
    scores = x
    for _ in range(6):  # e * total, half, exp2, * log2(e), float, scores - max. Fewer in 32 bits
        if not scores.src:
            return None
        scores = scores.src[0]
        if scores.shape == x.shape:
            again = scores.softmax(-1)
            detached = {u: u.src[0] for u in again.toposort() if u.op is Ops.DETACH}
            if again.substitute(detached) is x:
                return scores
    return None


def filled(x):
    """The number that fills all of x. Tensor.ones is a table in memory, but we know its numbers."""
    while x.op is not Ops.CONST:
        if x.op in GroupOp.Movement and x.op is not Ops.PAD:
            x = x.src[0]
        elif x.op is Ops.AFTER and x.src[1].op is Ops.STORE and len(x.src) == 2:
            place, x = x.src[1].src
            if not place.has_buffer_identity():  # only a part of it was filled
                return None
        else:
            return None
    return x.val


def value(x, at, score, pairs):
    """One number of the scores, given the product it's made from, which is added to `pairs`.

    We only look through number-by-number steps. Masks are worked out again from their formula.
    """
    if (known := filled(x)) is not None:
        return UOp.const(known, x.dtype)
    if x.shape == tuple(r.vmax + 1 for r in at) and (found := product(x, at)):
        pairs[x] = found
        return score
    if any(product(u, new_ranges(u.shape)) for u in x.backward_slice if u.op is Ops.CAST):
        if x.op not in GroupOp.Elementwise:
            return None
        src = [value(s, broadcast_ranges(x, s, at), score, pairs) for s in x.src]
        return None if any(s is None for s in src) else x.replace(src=tuple(src))
    if x.has_buffer_identity(after_ok=True):
        return x.index(*at)
    tables = {u: filled(u) for u in x.toposort() if u.op is Ops.AFTER}
    x = x.substitute({u: u.const_like(n) for u, n in tables.items() if n is not None})
    # Someone wrote into the others. Put a stand-in there, so the rewrites leave those writes alone.
    others = {UOp.alloc(u.shape, u.dtype, device=u.device): u for u in tables if tables[u] is None}
    x = x.substitute({u: stand_in for stand_in, u in others.items()})
    x = graph_rewrite(x.index(*at), pm_add_ranges + pm_convert_index_to_where, walk=True)
    x = graph_rewrite(x, pm_push_ranges, bottom_up=True)
    x = graph_rewrite(x, symbolic + pm_reduce_simplify + bare)
    reads = [u.src[0] for u in x.toposort() if u.op is Ops.INDEX]
    known = all(b.has_buffer_identity(after_ok=True) for b in reads)
    known = known and not any(u.op is Ops.REDUCE for u in x.toposort())
    return x.substitute(others) if known else None


# Find the blocks of scores that a mask hides completely.


def team_shape(size):
    """How many tiles of queries a team takes, and how many keys it does per step."""
    warps = next(w for w in (4, 2, 1) if size["query"] % (TILE * w) == 0)
    return warps, 32 if size["key"] % 32 == 0 else 16


def skipping(found):
    """When a team needs a block of keys (two steps), and a table of the blocks where v is odd."""
    size, loops, (v, v_at) = found["size"], found["loops"], found["reads"][2]
    warps, tall = team_shape(size)
    rows, block, key = TILE * warps, 2 * tall, loops["key"]
    allowed = unmasked(found["change"])
    if allowed is None or size["key"] % block or size["key"] < 4 * block:
        return None
    if key not in v_at or not all_int(v.shape):
        return None
    axis = v_at.index(key)
    before = reduce(lambda i, x: i * x[0] + x[1], zip(v.shape, v_at[:axis]), UOp.const(0))
    if v.shape[axis] % block or {key, loops["column"]} & set(before.ranges):
        return None
    team, step = UOp.range(size["query"] // rows, 1000), UOp.range(size["key"] // block, 1001)
    row, column = UOp.range(rows, 1002), UOp.range(block, 1003)
    spot = {loops["query"]: team * rows + row, key: step * block + column}
    needed = possible(allowed.substitute(spot), True, {row, column}).simplify()
    if needed.op is Ops.CONST:
        return None
    if not v.has_buffer_identity(after_ok=True):  # work it out once, for the table and the kernel
        v = table_of(v)
        found["reads"][2] = v, v_at
    blocks = v.shape[axis] // block
    odd = v.reshape(prod(v.shape[:axis]) * blocks, -1).cast(dtypes.float).isfinite().logical_not()
    odd = table_of(odd.cast(dtypes.int).max(-1))
    return dict(needed=needed, team=team, step=step, odd=odd, odd_at=before * blocks + step)


def table_of(x):
    place = UOp.alloc(x.shape, x.dtype, device=x.device)
    return place.after(place.store(x))


def unmasked(x):
    """Which scores a mask leaves alone, as a formula. All others are -inf. None if not masked."""
    if x.op is Ops.CAST:
        return unmasked(x.src[0])
    if x.op is not Ops.WHERE:
        return None
    allowed, score, other = x.src
    if is_minus_inf(score):
        allowed, score, other = allowed.logical_not(), other, score
    if not is_minus_inf(other):
        return None
    inner = unmasked(score)
    return allowed if inner is None else allowed & inner


def is_minus_inf(x):
    x = x.src[0] if x.op is Ops.CAST else x
    return x.op is Ops.CONST and x.val == -float("inf")


def possible(u, want, block):
    """Could u be `want` anywhere in the block? Says yes when it can't tell."""
    if u.op is Ops.CAST:
        return possible(u.src[0], want, block)
    if u.op in (Ops.AND, Ops.OR):
        a, b = (possible(s, want, block) for s in u.src)
        return a & b if (u.op is Ops.AND) == want else a | b
    if (
        u.op in (Ops.CMPNE, Ops.CMPEQ)
        and u.src[1].op is Ops.CONST
        and u.src[0].dtype is dtypes.bool
    ):
        same = u.src[1].val == (u.op is Ops.CMPEQ)
        return possible(u.src[0], want == same, block)
    if u.op is Ops.WHERE and u.dtype is dtypes.bool:
        c, a, b = u.src
        return possible((c & a) | (c.logical_not() & b), want, block)
    if any(i.op is Ops.INDEX and i.ranges for i in u.toposort()):
        return UOp.const(True)  # what is in memory isn't known yet
    if not any(r in block for r in u.ranges):
        return u if want else u.logical_not()
    if u.op is Ops.CMPLT and dtypes.is_int(u.src[0].dtype):
        # a < b is possible if the smallest a and the largest b allow it. "Not a < b" is b < a + 1.
        a, b = u.src if want else (u.src[1], u.src[0] + 1)
        low, high = edge(a, block, "vmin"), edge(b, block, "vmax")
        if low is not None and high is not None:
            return low < high
    return UOp.const(True)


def edge(u, block, side):
    """The smallest or largest value a sum takes in the block, as a formula of the other loops."""
    steps = list(graph_rewrite(u, symbolic + spread).split_uop(Ops.ADD))
    inside = [s for s in steps if any(r in block for r in s.ranges)]
    if any(r not in block for s in inside for r in s.ranges):
        return None
    return UOp.usum(*(s.const_like(getattr(s, side)) if s in inside else s for s in steps))


def kernel(found, skip, out, *inputs):
    size, loops, outer, reads = (found[x] for x in ("size", "loops", "outer", "reads"))
    # A mask or bias that has to be read from memory
    tables = {x: b for (x, at), b in zip(reads, inputs, strict=False) if not at}
    change = found["change"].substitute(tables)
    warps, tall = team_shape(size)
    groups, lanes = size["query"] // (TILE * warps), 32 * warps
    group = UOp.special(groups * prod(r.vmax + 1 for r in outer), "gidx0")
    lid, rest, where = UOp.special(lanes, "lidx0"), group // groups, {}
    for r in reversed(outer):
        where[r], rest = rest % (r.vmax + 1), rest // (r.vmax + 1)
    # A matrix instruction deals its tile out over 8 rows of 4 lanes. Each lane has 2 queries.
    four, eight = lid % 4, lid % 32 // 4
    row = [(group % groups * warps + lid // 32) * TILE + eight + 8 * m for m in PAIR]
    steps = size["key"] // tall
    start = UOp.range(steps, 0)
    turns = (start,)
    if skip:  # an inner loop does two steps, or none if the mask hides them. All lanes agree on it.
        pair = UOp.range(steps // 2, 0)
        spot = {**tables, **where, skip["team"]: group % groups, skip["step"]: pair}
        odd = inputs[-1].index(skip["odd_at"].substitute(spot)).load() > 0
        needed = skip["needed"].substitute(spot) | odd
        inner = UOp.range(needed.where(UOp.const(2), UOp.const(0)), 1)
        start, turns = pair * 2 + inner, (pair, inner)
    tiles = range(size["column"] // 8)
    wide = next(w for w in (8, 4, 2) if len(tiles) % w == 0)  # columns a lane reads in one go

    def key(k, n):
        return start * tall + 8 * k + n

    def column(tile, n):
        return (tile // wide * 8 + n) * wide + tile % wide

    def read(n, **at):
        spot = {**where, **{loops[name]: i for name, i in at.items()}}
        return inputs[n].index(*(i.substitute(spot) for i in reads[n][1])).load()

    def multiply(a, b, total):
        """Gives a lane 4 numbers: 2 for its first query, then 2 for its second."""
        return UOp.wmma(UOp.stack(*a), UOp.stack(*b), total, (8, 16, 16), 32)

    def registers(slot, *shape):
        return UOp.placeholder(shape, dtypes.float, slot, addrspace=AddrSpace.REG)

    def join(values, op, *after):
        """Combine what the 4 lanes working on the same rows have found."""
        desk = UOp.placeholder((lanes, 2), dtypes.float, 3, addrspace=AddrSpace.LOCAL)
        clear = desk.after(UOp.group(*after).barrier())
        put = UOp.group(*(clear[lid, m].store(values[m]) for m in PAIR)).barrier()
        all4 = [[desk.after(put)[lid - four + n, m].load() for n in range(4)] for m in PAIR]
        return [reduce(lambda a, b: a.alu(op, b), x) for x in all4]

    sums, weight, top = registers(0, len(tiles), 4), registers(1, 2), registers(2, 2)
    zero = UOp.group(sums.store(0.0), weight.store(0.0), top.store(-3e38))
    sums_now, weight_now, top_now = (r.after(zero, *turns) for r in (sums, weight, top))

    # Work out the scores, 8 keys at a time. A lane takes 4 neighbouring numbers of a row.
    numbers = [n * TILE + four * 4 for n in range(size["number"] // TILE)]
    queries = [
        [read(0, query=row[m], number=n + a + 2 * b) for b in PAIR for m in PAIR for a in PAIR]
        for n in numbers
    ]
    scores = [], []
    for k in range(tall // 8):
        total = UOp.const((0.0,) * 4, dtypes.float)
        for n, left in zip(numbers, queries, strict=True):
            right = [read(1, key=key(k, eight), number=n + i) for i in range(4)]
            total = multiply(left, right, total)
        for m in PAIR:
            for a in PAIR:
                spot = {**where, loops["query"]: row[m], loops["key"]: key(k, four * 2 + a)}
                spot[found["score"]] = total.index(a + 2 * m)
                scores[m].append(change.substitute(spot).cast(dtypes.float))

    # Turn them into weights, and scale down what was summed already if the maximum went up.
    old = [top_now[m].load() for m in PAIR]
    best = [reduce(UOp.maximum, scores[m], old[m]) for m in PAIR]
    best = join(best, Ops.MAX, zero, *turns)
    shrink = [((old[m] - best[m]) * log2(e)).exp2() for m in PAIR]
    parts = [[((s - best[m]) * log2(e)).exp2() for s in scores[m]] for m in PAIR]
    stores = [weight[m].store(UOp.usum(weight_now[m].load() * shrink[m], *parts[m])) for m in PAIR]

    # Mix the values, 16 keys at a time.
    for t in tiles:
        total = sums_now[t].load() * UOp.stack(*(shrink[m] for m in PAIR for _ in PAIR))
        for k in range(0, tall // 8, 2):
            left = [parts[m][2 * (k + b) + a] for b in PAIR for m in PAIR for a in PAIR]
            right = [
                read(2, key=key(k + b, four * 2 + a), column=column(t, eight))
                for b in PAIR
                for a in PAIR
            ]
            total = multiply([x.cast(dtypes.half) for x in left], right, total)
        stores.append(sums[t].store(total))
    stores = UOp.group(*stores)
    end = UOp.group(stores, *(top.after(stores)[m].store(best[m]) for m in PAIR)).end(*turns)

    total = join([weight.after(end)[m].load() for m in PAIR], Ops.ADD, end)
    answer = [
        out.index(*(where[r] for r in outer), row[m], column(t, four * 2 + a)).store(
            (sums.after(end)[t, a + 2 * m].load() / total[m]).cast(out.dtype)
        )
        for t in tiles
        for m in PAIR
        for a in PAIR
    ]
    # tinygrad can't count the steps of a loop whose length isn't known, so that count stays empty.
    count = Estimates() if skip else None
    return UOp.group(*answer).sink(arg=KernelInfo("one_kernel", optimized=True, estimates=count))
