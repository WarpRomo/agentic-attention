"""Use the NPU's own softmax for attention, without losing small weights.

With 1,024 tokens the table of scores doesn't fit in the NPU's own memory. tinygrad's softmax goes
over it about six times (maximum, subtract, exp, sum and so on), and Intel's softmax only once. But
that one makes 0 of every weight below 2 ** -14, and thousands of those can add up.

softmax(x) is softmax(x / 2) squared, divided by the sum of the squares. Halving the scores keeps
small weights large enough: 2 ** -14 is only reached by weights that are far smaller. The sum is a
matrix multiply with a column of ones, and we divide the answer by it instead of all weights.

Before that division the answer can be too large for 16 bits. So the values are multiplied twice,
as they are and scaled down. Where the first overflows, we take the second.

If several query heads share keys and values, those aren't repeated. The heads' queries become
more rows for the same table instead.

Intel's compiler stops with an error if the scores are a sum of two whole tables, like one head's
scores and an added mask. So those are left as they are.
"""

from math import nan, prod

from tinygrad import dtypes
from tinygrad.helpers import all_int
from tinygrad.uop.ops import GroupOp, Ops, UOp

CHIPS = ["NPU"]
BOOST = 64.0  # weights are this much larger before they are squared, so at most 4096 after


def graph(tensors):
    new = {}
    for u in tensors.toposort():
        src = tuple(new.get(s, s) for s in u.src)
        new[u] = same = u if src == u.src else u.replace(src=src)
        if (found := product(same)) is None:
            continue
        a, b, times = found
        keys, columns = b.shape[-1], b.shape[-2]
        # The second multiply has to be small next to the trips we save. What is still lost grows
        # with keys ** 2: the most that was found is 1.06% with 2,048 keys, so stop before that.
        scores = softmax(a) if 2 * columns <= keys <= 1024 else None
        if scores is not None and not sum_of_tables(scores):
            new[u] = mix(scores, b).reshape(u.shape).cast(u.dtype)
        elif times > 1:
            new[u] = (a @ b.transpose(-1, -2)).reshape(u.shape).cast(u.dtype)
    return None if new[tensors] is tensors else new[tensors]


# ---- recognising it


def product(u):
    """(a, b, times) if u is a @ b.T, both as (tables, rows, numbers). Each b serves `times` heads,
    whose rows are below each other in a."""
    if u.op is not Ops.REDUCE or u.arg != (Ops.ADD, 1) or u.src[0].op is not Ops.PERMUTE:
        return None
    x, last = u.src[0].src[0], u.src[0].ndim - 1
    if u.src[0].marg != (last, *range(last)):
        return None
    x = x.src[0] if x.op is Ops.CAST else x
    if x.op is not Ops.MUL or x.dtype not in (dtypes.half, dtypes.float) or x.ndim < 3:
        return None
    for a, b in (x.src, x.src[::-1]):
        if a.ndim == b.ndim == x.ndim and all_int(a.shape + b.shape):
            fits = a.shape[:-3] == b.shape[:-3] and a.shape[-1] == b.shape[-1]
            if fits and a.shape[-2] == b.shape[-3] == 1:
                b, times = not_repeated(b)
                tables = prod(b.shape[:-3])
                a = a.reshape(tables, times * a.shape[-3], a.shape[-1])
                return a, b.reshape(tables, *b.shape[-2:]), times
    return None


def not_repeated(x):
    """(x without the repeats, how many) if its last dimension before the tables, the heads, was
    made by repeating each one. Otherwise (x, 1)."""
    axis, moves, y = x.ndim - 4, [], x
    while axis >= 0 and y.op in (Ops.RESHAPE, Ops.PERMUTE):
        old = y.src[0]
        if y.op is Ops.RESHAPE and repeats(old, axis + 1):
            heads, times = old.shape[axis : axis + 2]
            if y.shape == (*old.shape[:axis], heads * times, *old.shape[axis + 2 :]):
                one = tuple((0, 1) if i == axis + 1 else None for i in range(old.ndim))
                y = old.shrink(one).reshape(*y.shape[:axis], heads, *y.shape[axis + 1 :])
                for m in reversed(moves):  # the same steps again, with fewer heads
                    fewer = (*m.shape[:axis], heads, *m.shape[axis + 1 :])
                    y = y.permute(m.marg) if m.op is Ops.PERMUTE else y.reshape(fewer)
                return y, times
        before = tuple(range(axis + 1)) if y.op is Ops.PERMUTE else old.shape[: axis + 1]
        if before != (y.marg if y.op is Ops.PERMUTE else y.shape)[: axis + 1]:
            break  # this step changes the heads
        moves.append(y)
        y = old
    return x, 1


def repeats(x, axis):
    """Does x hold the same numbers all along this dimension?"""
    if x.op is Ops.PERMUTE and axis < x.ndim:
        x, axis = x.src[0], x.marg[axis]
    return x.op is Ops.EXPAND and axis < len(x.marg)


def softmax(x):
    """The scores, if x is softmax(scores): build it again, and see if it's equal."""
    while x.op is Ops.RESHAPE and x.src[0].shape[-1:] == x.shape[-1:]:
        x = x.src[0]
    scores = x
    for _ in range(6):  # e * total, half, exp2, * log2(e), float, scores - max. Fewer in 32 bits
        if not scores.src:
            return None
        scores = scores.src[0]
        if scores.shape == x.shape:
            again = scores.softmax(-1)
            detached = {u: u.src[0] for u in again.toposort() if u.op is Ops.DETACH}
            if again is x or again.substitute(detached) is x:
                return scores
    return None


def sum_of_tables(x):
    """Is x a + b, where neither repeats its numbers? A mask that heads share does repeat."""
    while x.op is Ops.RESHAPE:
        x = x.src[0]
    parts = list(x.src) if x.op is Ops.ADD else []
    for i, part in enumerate(parts):
        while part.op in GroupOp.Movement:
            part = part.src[0]
        parts[i] = prod(part.shape)
    return bool(parts) and min(parts) >= prod(x.shape)


# ---- writing it


def native(name, like, *reads, more=()):
    return UOp(Ops.NATIVE, src=(like, *reads), arg=(name, *more))


def mix(scores, values):
    """softmax @ values.T, as (all rows, columns)."""
    tables, columns, keys = values.shape
    flat = scores.reshape(prod(scores.shape[:-1]), keys)
    rows, one = flat.shape[0], UOp.const(1.0, flat.dtype)
    half = flat * 0.5
    weights = native("softmax", half, half, more=(1,)) * BOOST
    weights = weights * weights
    # Really a table: npu.py keeps a repeated number once, and then this is no matrix multiply.
    ones = native("broadcast", one._broadcast_to((1, keys, 1)), one, more=((1, keys, 1),))
    total = (weights.reshape(1, rows, keys) @ ones).reshape(rows, 1)
    # Intel's softmax gives only zeros if every score is -infinity, and NaN is right.
    share = (total > 0).where(total.reciprocal(), nan)
    weights = weights.reshape(tables, rows // tables, keys)
    values = values.cast(flat.dtype).transpose(-1, -2)
    plain = (weights @ values).reshape(rows, columns)
    scale = BOOST * BOOST  # the weights of a row add up to this at most, so no sum overflows
    small = (weights @ (values * (1 / scale)).contiguous()).reshape(rows, columns) * share
    # Rounding can lift an answer just over the largest number. Infinities are far above `near`.
    near = native("abs", small, small) < 1.01 * 65536 / scale
    small = near.where(native("clamp", small, small, more=(-65504 / scale, 65504 / scale)), small)
    fits = native("abs", plain, plain) < 65000.0  # not for infinity and NaN, `small` has those too
    return fits.where(plain * share, small * scale)
