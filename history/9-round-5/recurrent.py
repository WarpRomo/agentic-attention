"""Run a memory that every token changes in one kernel, and keep the memory in registers.

In recurrent attention, like Gated DeltaNet, each token reads a table, changes it, and hands it to
the next token. tinygrad makes a kernel for every few tokens, and each of them works out the table
again from the start. But a row of the table only ever needs itself: every sum runs along the row.
So here 8 lanes share a row. They read it once, take it through all the tokens in registers, join
their sums through local memory, and write it once. A team of 32 lanes does 4 rows.

With a single token nothing is worked out twice, and the old table may need an extra copy first. So
this is only done for two tokens or more.
"""

from functools import cache, reduce
from math import prod
from pathlib import Path

from tinygrad.codegen.rangeify import broadcast_ranges, new_ranges
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import all_int
from tinygrad.uop.ops import GroupOp, KernelInfo, Ops, UOp

from compiler import load

CHIPS = ["CUDA"]
NEEDS = ["one_kernel"]
one_kernel = load(Path(__file__).with_name("one_kernel.py"))
FLOATS = (dtypes.half, dtypes.float)
SHARE = 8  # lanes per row


class Unfit(Exception):
    """The program does something else than we expect, so leave it alone."""


def graph(tensors):
    # Everything that is written to memory: {what other steps read: (the place or None, the value)}
    written = {}
    for u in tensors.toposort():
        if u.op is Ops.AFTER and len(u.src) == 2 and u.src[1].op is Ops.STORE:
            written[u] = u.src[1].src[:2]
        elif u.op is Ops.STAGE and len(u.src) == 1:
            written[u] = None, u.src[0]
    steps = {u: value.toposort(gate=lambda x: not stored(x)) for u, (_, value) in written.items()}
    new = {}
    for table, (_, value) in written.items():
        if table in new or value.ndim < 2 or not all_int(value.shape):
            continue
        sums = follow_table(steps[table], value.shape)[2]
        answers = [u for u in written if u is not table and u not in new and sums & steps[u].keys()]
        if not answers:
            continue
        together = reduce(dict.__or__, (steps[u] for u in [table, *answers]))
        parts = follow_table(together, value.shape)
        try:
            new |= kernel({u: written[u] for u in [table, *answers]}, *parts)
        except Unfit:
            continue
    return tensors.substitute(new) if new else None


def stored(x):
    return x.op in (Ops.STAGE, Ops.AFTER) or x.has_buffer_identity()


def follow_table(steps, shape):
    """The old table, all that is worked out from it, and the sums among that."""
    old, summed, changed = set(), set(), set()
    for u in steps:
        old |= {s for s in u.src if stored(s) and s._shape == shape}
        if u.op is Ops.REDUCE or any(s in summed for s in u.src):
            summed.add(u)
        elif u._shape == shape and u.device is not None:
            old.add(u)
        if u not in old and any(s in old or s in changed for s in u.src):
            changed.add(u)
    return old, changed, {u for u in changed if u.op is Ops.REDUCE}


def simple(x):
    """Is x only worked out number by number, from tables in memory?"""
    fine = (GroupOp.Elementwise | GroupOp.Movement | {Ops.CONST, Ops.STACK}) - {Ops.PAD, Ops.BITCAST}
    return all(u.op in fine for u in x.toposort(gate=lambda u: not stored(u)))


def flat(shape, at):
    """Where number x[at] is in memory."""
    return reduce(lambda total, step: total * step[0] + step[1], zip(shape, at), UOp.const(0))


def kernel(written, old, changed, sums):
    (table, (_, value)), *answers = written.items()
    at = tuple(UOp.const(0) if r.vmax == 0 else r for r in new_ranges(value.shape))
    along, length = at[-1], value.shape[-1]
    rows = [r for r in at if r.op is Ops.RANGE and r is not along]
    few, teams = length // SHARE, prod(r.vmax + 1 for r in rows) // 4
    if length % SHARE or not 1 <= few <= 32 or not rows:
        return unfit()
    if prod(r.vmax + 1 for r in rows) % 4 or len(sums) > 256:
        return unfit()  # the sums have to fit in local memory
    team, lane = UOp.special(teams, "gidx0"), UOp.special(32, "lidx0")

    @cache
    def spot(i):
        """Which number the lane works on: its number i of its row."""
        where, rest = {along: lane % SHARE * few + i}, team * 4 + lane // SHARE
        for r in reversed(rows):
            where[r], rest = rest % (r.vmax + 1), rest // (r.vmax + 1)
        return where

    # The kernel is one long line of steps. Everything we read waits for the last step before it,
    # because otherwise all tokens would be read at the start and fill up the registers.
    before, inputs, known = [], {}, {}
    desk = UOp.placeholder((len(sums) * 32,), dtypes.float, 0, AddrSpace.LOCAL)
    joined = iter(range(len(sums)))
    follow = cache(one_kernel.follow)

    def read(x, at, where):
        index = flat(x.shape, at) if x._shape and all_int(x.shape) else unfit()
        if x.dtype not in FLOATS or x.device is None or one_kernel.moving(index):
            return unfit()
        if x not in inputs:
            slot = len(written) + len(inputs)
            inputs[x] = UOp.placeholder((prod(x.shape),), x.dtype, slot)
        return inputs[x].after(*before).index(index.substitute(where)).load()

    def join(part):
        """Add up what the lanes of a row have found."""
        if (n := next(joined, None)) is None:
            return unfit()
        put = desk.after(*before).index(n * 32 + lane).store(part).barrier()
        before[:] = [put]
        first = n * 32 + lane // SHARE * SHARE
        return UOp.usum(*(desk.after(put).index(first + i).load() for i in range(SHARE)))

    def number(x, at, i):
        """x[at], for the lane's number i of its row."""
        x, at = follow(x, at)
        key = x, at, i if along in UOp.sink(*at).ranges else 0
        if key not in known:
            known[key] = work_out(*key)
        return known[key]

    def work_out(x, at, i):
        if x.op is Ops.CONST:
            return x
        widened = x.op is Ops.CAST and x.dtype in FLOATS and x.src[0].dtype in FLOATS
        inline = widened or (x in old and not stored(x) and simple(x))
        if x in changed or x.device is None or inline:
            if x.op is Ops.STACK and at[0].op is Ops.CONST:
                return number(x.src[at[0].val], at[1:], i)
            if x.op in GroupOp.Elementwise and x.op is not Ops.BITCAST:
                src = (number(s, broadcast_ranges(x, s, at), i) for s in x.src)
                return x.replace(src=tuple(src))
            if x.op is Ops.REDUCE and x.arg == (Ops.ADD, 1) and x.dtype is dtypes.float:
                if x.src[0].shape[0] == length and along not in UOp.sink(*at).ranges:
                    whole = (along, *at)
                    return join(UOp.usum(*(number(x.src[0], whole, n) for n in range(few))))
            return unfit()
        return read(x, at, spot(i))  # tinygrad works it out first, in a kernel of its own

    places = {
        u: UOp.alloc(u.shape, u.dtype, device=u.device) if place is None else place
        for u, (place, _) in written.items()
    }
    outs = {
        u: UOp.placeholder((prod(p.shape),), p.dtype, n) for n, (u, p) in enumerate(places.items())
    }
    if not all(p.has_buffer_identity() for p in places.values()):
        return unfit()

    # First what every token reads, in order. The numbers of a row are needed for the next token.
    for u, (_, answer) in answers:
        axes = new_ranges(answer.shape)
        x, inner = follow(answer, axes)
        token, inner = (inner[0], inner[1:]) if x.op is Ops.STACK else (None, inner)
        tokens = x.src if x.op is Ops.STACK else (x,)
        own = [r for r in inner if r.op is not Ops.CONST]
        if [(r.op, r.vmax) for r in own] != [(r.op, r.vmax) for r in rows]:
            return unfit()  # it isn't one number per row
        if len(tokens) < 2 or token.op is not Ops.RANGE:
            return unfit()
        names = dict(zip(own, rows))
        for t, one in enumerate(tokens):
            now = names | {token: UOp.const(t)}
            index = flat(answer.shape, axes).simplify().substitute(now)
            found = number(one, tuple(names.get(r, r) for r in inner), 0)
            before.append(outs[u].index(index.substitute(spot(0))).store(found))
    # Then the new table.
    index = flat(value.shape, at)
    stores = [
        outs[table].index(index.substitute(spot(i))).store(number(value, at, i))
        for i in range(few)
    ]

    # Don't write into something we still read, or wait for something that waits for us.
    taken = {p.storage_base for p in places.values()}
    for x in inputs:
        if x.storage_base in taken or any(u in x.backward_slice_with_self for u in written):
            return unfit()
    body = UOp.group(*before, *stores).sink(arg=KernelInfo("recurrent", optimized=True))
    call = body.call(*places.values(), *inputs)
    return {u: (p if u.op is Ops.STAGE else u.src[0]).after(call) for u, p in places.items()}


def unfit():
    raise Unfit
