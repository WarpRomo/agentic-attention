"""Do more in each step when a language model writes, which is one token at a time.

A single token is so little work that starting a step on the GPU often takes longer than the step
itself. So here we save steps, and gladly work something small out twice:

- Before each layer a token is divided by its own size, which takes a sum over all its numbers. That
  was a step of its own. But sum(w * x / size) is sum(w * x) / size, and the layer reads all of x
  anyway. So it now finds the size along the way.
- `gate * sigmoid(gate).contiguous() * up` asks for a step just for the sigmoid, although the next
  step reads the same gate. Without it, tinygrad works out gate, sigmoid and up in one step.

`share_reads` then plans these steps with several sums.
"""

from math import prod

from tinygrad.dtype import dtypes
from tinygrad.helpers import all_int
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UPat, graph_rewrite

CHIPS = ["CUDA"]
NEEDS = ["share_reads"]
ROWS = 2**14  # with more rows than this, finding the size again for each team isn't cheap
MOVES = GroupOp.Movement - {Ops.PAD}
MATH = GroupOp.Elementwise - {Ops.BITCAST}


def graph(tensors):
    users = {}
    for u in tensors.toposort():
        for s in u.src:
            users.setdefault(s, []).append(u)
    extra = {u: u.src[0] for u in users if u.op is Ops.STAGE and not_needed(u, users[u])}
    new = graph_rewrite(tensors.substitute(extra), rules, ctx={}, name="sizes inside layers")
    return None if new is tensors else new


def count(x):
    return prod(x.shape) if all_int(x.shape) else 0


def not_needed(step, users):
    """Is this a step for one token, that only reads what the next step reads too?"""
    if len(step.src) != 1 or step.src[0].op not in MATH or not step.shape:
        return False
    if count(step) == 0 or count(step) != step.shape[-1]:
        return False
    return all(u.op in MATH and tables(step.src[0]) <= tables(u) for u in users)


def tables(x):
    """What x is worked out from, number by number."""
    steps = x.toposort(gate=lambda u: u.op in MATH)
    return {s for u in steps for s in u.src if s not in steps and s.device is not None}


def size_inside(ctx, total):
    """sum(w * x * size) becomes sum(w * x) * size, with a size that is worked out in every row."""
    if total.arg != (Ops.ADD, 1) or len(total.src) != 1 or total.dtype is not dtypes.float:
        return None
    rows, length = count(total), total.src[0].shape[0]
    if not 1 < rows <= ROWS or not count(total.src[0]) or (found := take_out(total.src[0])) is None:
        return None
    rest, size = found
    # tinygrad gives a number that several layers use a step of its own. So each layer gets its own
    # version, which only differs in how many empty dimensions it has.
    ctx[size] = ctx.get(size, 0) + 1
    size = in_every_row(size, length, (1,) * ctx[size] + (rows,))
    if size is None or not size.shape or size.dtype is not dtypes.float:
        return None
    return total.replace(src=(rest,)) * size.reshape(total.shape)


def take_out(x):
    """Split a product into the rest and a factor that is a single number, if it has one."""
    if x.device is None:  # a constant
        return None
    if count(x) == 1:
        return x.const_like(1), x
    for i, s in enumerate(x.src if x.op is Ops.MUL else x.src[:1] if x.op in MOVES else ()):
        if (found := take_out(s)) is not None:
            return x.replace(src=(*x.src[:i], found[0], *x.src[i + 1 :])), found[1]
    return None


def in_every_row(x, length, shape):
    """Work out a single number again for a whole shape. It has to come from sums of our length."""
    if x.op is Ops.CONST:
        return x
    if x.op in MOVES:
        return in_every_row(x.src[0], length, shape)
    if x.op is Ops.REDUCE and x.arg == (Ops.ADD, 1) and x.src[0].shape == (length, *x.shape):
        table = x.src[0].reshape((length, *(1 for _ in shape)))
        return table.expand((length, *shape)).reduce(arg=x.arg)
    if x.op not in MATH:
        return None
    src = [in_every_row(s, length, shape) for s in x.src]
    return None if any(s is None for s in src) else x.replace(src=tuple(src))


rules = PatternMatcher([(UPat(Ops.REDUCE, name="total"), size_inside)])
