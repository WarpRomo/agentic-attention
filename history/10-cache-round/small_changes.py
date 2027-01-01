"""Keep a memory table as the old table plus a short list of changes, instead of rewriting it.

In recurrent attention, like Gated DeltaNet, every token fades a big table and adds column * row to
it, and then reads it with sum(table * row). A chip that only runs whole operations goes through the
full table several times per token. But after t tokens the table is just

    fade * old table + column_1 * row_1 + ... + column_t * row_t      (each with its own fade)

so reading it takes the old table times the reading row, plus a few products of short vectors. All
readings of the old table become one matrix multiply, and the new table is made once, at the end.

An infinite column makes a row of the table infinite. Reading that gives infinity if all products
have the same sign, and infinity - infinity = NaN if not. So we also compare the signs of every two
rows. Rows have to be divided by their own size, because then they never hold an infinity themselves.
"""

from functools import reduce
from math import inf, isfinite, nan, prod
from operator import mul

from tinygrad.helpers import all_int
from tinygrad.uop.ops import GroupOp, Ops, UOp

CHIPS = ["NPU"]
MOVES = GroupOp.Movement | {Ops.CAST}


def graph(tensors):
    tried, start = set(), tensors
    while True:
        users = {}
        for u in tensors.toposort():
            for s in u.src:
                users.setdefault(s, []).append(u)
        # The last change of a table comes first here, and it leads to all the earlier ones.
        last = next((u for u in reversed(users) if u not in tried and change(u)), None)
        if last is None:
            return None if tensors is start else tensors
        states, changes, fades = follow(last)
        tried |= states.keys()
        if new := rewrite(last, states, changes, fades, users):
            tensors = tensors.substitute(new)


# ---- recognising it


def factors(x):
    return [f for s in x.src for f in factors(s)] if x.op is Ops.MUL else [x]


def matrix(x):
    """The last two sizes."""
    return ((1, 1) + x.shape)[-2:]


def change(u):
    """(table, column, row) if u is table + column * row."""
    if u.op is not Ops.ADD or u.ndim < 2 or not all_int(u.shape) or min(u.shape[-2:]) < 2:
        return None
    for table, x in (u.src, u.src[::-1]):
        if table.shape == u.shape and x.op is Ops.MUL:
            columns = [f for f in factors(x) if matrix(f)[1] == 1]
            rows = [f for f in factors(x) if matrix(f)[1] > 1]
            if columns and rows and all(matrix(f)[0] == 1 for f in rows):
                return table, reduce(mul, columns), reduce(mul, rows)
    return None


def follow(u):
    """Walk back to the old table. states: {table: (changes, fades) so far}, the old one first."""
    path, shape = [], u.shape
    while True:
        if found := change(u):
            path.append((u, found[1:], None))
            u = found[0]
            continue
        fade = [s for s in u.src if matrix(s) == (1, 1)] if u.op is Ops.MUL else []
        table = [s for s in u.src if s.shape == shape] if fade else []
        if not table:
            break
        path.append((u, None, fade[0]))
        u = table[0]
    states, changes, fades = {u: (0, 0)}, [], []
    for table, columns_rows, fade in reversed(path):
        if fade is None:
            changes.append((*columns_rows, len(fades)))
        else:
            fades.append(fade)
        states[table] = len(changes), len(fades)
    return states, changes, fades


def is_number(x):
    """Is x a number in the code, or 1 / one?"""
    while x.op in MOVES | {Ops.RECIP}:
        x = x.src[0]
    return x.op is Ops.CONST and isfinite(x.arg) and x.arg != 0


def divided_by_its_size(x):
    """Is x = y / sqrt(sum(y * y) + ...)? Then an infinity in y has become NaN.

    The sum may be a mean, and the result may be multiplied by numbers and moved around."""
    while x.op in MOVES:
        x = x.src[0]
    parts = factors(x)
    fine = MOVES | {Ops.RECIP, Ops.SQRT, Ops.ADD, Ops.MAX, Ops.REDUCE, Ops.CONST, Ops.STACK}
    for y in parts:
        square = y.alu(Ops.MUL, y)
        for size in parts:
            steps = size.toposort(gate=lambda u, s=square: u is not s)
            scaled = [u for u in steps if u.op is Ops.MUL and any(map(positive, u.src))]
            inside = [u.op for u in steps if u not in scaled]
            turned = [u for u in steps if u.op is Ops.RECIP and not is_number(u)]
            sums = [u for u in steps if u.op is Ops.REDUCE and square in u.backward_slice]
            if len(turned) == 1 and sums and set(inside) <= fine:
                return True
    rest = [p for p in parts if not is_number(p)]
    return len(rest) == 1 and rest[0] is not x and divided_by_its_size(rest[0])


def positive(x):
    """Is x surely above 0, like a sigmoid?"""
    while x.op in MOVES - {Ops.PAD}:
        x = x.src[0]
    if x.op in (Ops.ADD, Ops.MUL, Ops.RECIP):
        return all(map(positive, x.src))
    return x.op is Ops.EXP2 or (x.op is Ops.CONST and x.arg > 0)


def readings(table, users, states, shape):
    """All sum(table * row) as [(sum, row)], and if something else uses the table too."""
    found, order = [], (len(shape) - 1, *range(len(shape) - 1))
    others = False
    for product in (u for u in users.get(table, []) if u not in states):
        moved = users.get(product, []) if product.op is Ops.MUL and product.shape == shape else []
        totals = [t for m in moved for t in users.get(m, [])]
        row = product.src[product.src[0] is table] if moved else table
        if (
            row is not table
            and matrix(row) == (1, shape[-1])
            and all(m.op is Ops.PERMUTE and m.marg == order for m in moved)
            and all(t.op is Ops.REDUCE and t.arg == (Ops.ADD, 1) for t in totals)
        ):
            found += [(t, row) for t in totals]
        else:
            others = True
    return found, others


# ---- writing it


def numbers(values, shape, dtype):
    return UOp.const(tuple(map(float, values)), dtype).reshape(shape)


def cut(x, axis, begin, end):
    return x.shrink(tuple((begin, end) if i == x.ndim + axis else None for i in range(x.ndim)))


def side_by_side(parts, shape):
    """Rows of this shape, (..., 1, n), as one table. If they were cut from a table, take that."""
    lead, count = shape[:-2], len(parts)
    parts = [p._broadcast_to(shape) for p in parts]
    cuts = [p.src[0] if p.op is Ops.RESHAPE else p for p in parts]
    if all(c.op is Ops.SHRINK and c.src[0] is cuts[0].src[0] for c in cuts):
        table = cuts[0].src[0]
        for axis, size in enumerate(table.shape):
            whole = [(0, s) for s in table.shape]
            each = [(*whole[:axis], (i, 1), *whole[axis + 1 :]) for i in range(count)]
            if size == count and prod(table.shape[:axis]) == prod(lead):
                if [tuple(c.marg) for c in cuts] == each:
                    return table.reshape(*lead, count, shape[-1])
    return UOp.stack(*(p.reshape(*lead, shape[-1]) for p in parts), dim=len(lead))


def faded(fades, until, since, lead, dtype):
    """A table with the product of fades[since:until], for every `until` (row) and `since`."""
    size = len(until), len(since)
    if not fades:
        return UOp.const(1.0, dtype)._broadcast_to((*lead, *size))
    count, rest = len(fades), []
    fades = side_by_side([f.cast(dtype) for f in fades], (*lead, 1, 1)).reshape(*lead, count, 1, 1)
    at = numbers(range(count), (count, 1, 1), dtype)
    after = numbers([s - 0.5 for s in since], (1, 1, size[1]), dtype) < at
    before = at < numbers([u - 0.5 for u in until], (1, size[0], 1), dtype)
    x = (after & before).where(fades, 1.0)
    while count > 1:  # multiply the first half with the second
        if count % 2:
            rest.append(cut(x, -3, count - 1, count))
        count //= 2
        x = cut(x, -3, 0, count) * cut(x, -3, count, 2 * count)
    return reduce(mul, rest, x).reshape(*lead, *size)


def native(name, x):
    flat = x.reshape(prod(x.shape[:-1]), x.shape[-1])
    return UOp(Ops.NATIVE, src=(flat, flat), arg=(name,)).reshape(x.shape)


def same_sign(a, b):
    """For every row of a and of b: 1 if all their products are above 0, -1 if all are below, or 0.

    It's 0 too for rows so long that 16 bits can't count them exactly."""
    size, one = a.shape[-1], UOp.const(1.0, a.dtype)
    if size > 2048:
        return UOp.const(0.0, a.dtype)._broadcast_to((*a.shape[:-1], b.shape[-2]))
    agree = native("sign", a) @ native("sign", b).transpose(-1, -2)
    minus = UOp.const(-1.0, a.dtype)
    return (agree > size - 0.5).where(one, (agree < 0.5 - size).where(minus, 0.0))


def rewrite(last, states, changes, fades, users):
    """{what we replace: what it becomes}, or None if it isn't safe or not worth it."""
    shape, dtype, count = last.shape, last.dtype, len(changes)
    lead, (height, width) = shape[:-2], shape[-2:]
    old, *tables = states
    if count < 2 or 2 * count > min(height, width):
        return None
    reads, whole = [], False
    for table in tables:
        found, whole = readings(table, users, states, shape)
        if whole and table is not last:
            return None  # it has to be written out in between
        reads += [(total, row, *states[table]) for total, row in found]
    columns, rows, since = zip(*changes)
    row_shape = (*lead, 1, width)
    # Rows and fades must not depend on the table, only columns may.
    known = UOp.sink(*rows, *fades, *(r[1] for r in reads)).toposort()
    if any(t in known for t in tables):
        return None
    if not all(map(positive, fades)):
        return None  # a fade below 0 would turn the sign of an infinity around
    if not all(divided_by_its_size(r) for r in {*rows, *(r[1] for r in reads)}):
        return None
    needed = UOp.sink(*columns).toposort()
    first = sorted((r for r in reads if r[0] in needed), key=lambda r: r[2:])
    later = sorted((r for r in reads if r[0] not in needed), key=lambda r: r[2:])
    keys = side_by_side(rows, row_shape)

    # Read the old table for all tokens at once, and see how much each row looks like each other.
    groups = [side_by_side([r[1] for r in g], row_shape) for g in (first, later) if g]
    if len(groups) == 2 and len(first) != len(later):
        groups = [side_by_side([r[1] for r in first + later], row_shape)]
    asked = groups[0] if len(groups) == 1 else groups[0].cat(groups[1], dim=-2) if groups else None
    if asked is not None:
        from_old = (old @ asked.transpose(-1, -2)).transpose(-1, -2)
        alike, signs = asked @ keys.transpose(-1, -2), same_sign(asked, keys)

    def prepare(group, begin):
        """What the group reads in the old table, how much of each column, which columns, and
        what an infinite column is multiplied with: 1, -1, or 0 to get NaN."""
        end = begin + len(group)
        fade = faded(fades, [r[3] for r in group], (0, *since), lead, dtype)
        seen = numbers(range(count), (1, count), dtype) < numbers(
            [r[2] - 0.5 for r in group], (len(group), 1), dtype
        )
        parts = seen.where(cut(fade, -1, 1, count + 1) * cut(alike, -2, begin, end), 0.0)
        infinite = seen.where(cut(signs, -2, begin, end), 0.0)
        return cut(from_old, -2, begin, end) * cut(fade, -1, 0, 1), parts, seen, infinite

    # Columns need earlier columns, so work them out in turn, and add each to the later readings.
    new, ready, done = {}, [], 0
    if first:
        waiting, parts, _, infinite = prepare(first, 0)
    for i, column in enumerate(columns):
        begin = done
        while done < len(first) and first[done][2] <= i:
            total = first[done][0]
            new[total] = cut(waiting, -2, done - begin, done - begin + 1).reshape(total.shape)
            done += 1
        column = column.substitute(new)._broadcast_to((*lead, height, 1))
        ready.append(column.reshape(*lead, 1, height))
        if done < len(first):
            waiting = cut(waiting, -2, done - begin, len(first) - begin)
            here = (*(None for _ in lead), (done, len(first)), (i, i + 1))
            fine = native("abs", ready[-1]) < inf
            waiting = waiting + fine.where(parts.shrink(here), infinite.shrink(here)) * ready[-1]
    ready = side_by_side(ready, (*lead, 1, height))

    if later:
        answer, parts, seen, infinite = prepare(later, len(first))
        one, zero, minus = (UOp.const(x, dtype) for x in (1.0, 0.0, -1.0))
        size = native("abs", ready)
        fine, endless = size < inf, size > 65504  # the largest 16-bit number. NaN is neither
        answer = answer + parts @ fine.where(ready, 0.0)
        odd = seen.where(one, zero) @ fine.where(zero, one)
        # 1 for infinity, -1 for minus infinity, 0 for NaN. If they all agree, the sum is infinite.
        total = infinite @ endless.where((ready > 0).where(one, minus), zero)
        agree = native("abs", total) > odd - 0.5
        # Intel's compiler makes 65504 of an infinity in the code, and 1 / 0 is 10000. So use the
        # infinity that is in the columns.
        top = endless.where(size, zero).max(-2, keepdim=True)
        answer = answer + (odd > 0.5).where(agree.where(total, nan) * top, zero)
        for i, (total, *_) in enumerate(later):
            new[total] = cut(answer, -2, i, i + 1).reshape(total.shape)
        for u in users[later[0][0]]:  # usually they are put together again
            if u.op is Ops.STACK and u.src == tuple(r[0] for r in later):
                new[u] = answer.permute(len(lead), *range(len(lead)), len(lead) + 1)
    if whole:
        fade = faded(fades, [states[last][1]], (0, *since), lead, dtype)
        scaled = keys * cut(fade, -1, 1, count + 1).transpose(-1, -2)
        new[last] = old * cut(fade, -1, 0, 1) + ready.transpose(-1, -2) @ scaled
    return new
