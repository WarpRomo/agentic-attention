"""Cut attention into pieces that only hold what each token can see.

With a causal mask or a sliding window, most query-key pairs are hidden, but the program computes
them all and then hides them. If the mask only depends on sizes, we work it out while compiling.
Then the queries are cut into pieces, and each piece gets only the keys from the first to the last
that one of its tokens can see. The rest is never computed.
"""

import numpy as np

CHIPS = ["CPU", "CUDA"]
PIECES = 8
LEAST = 0.25  # the share of the work that has to go away


def graph(program):
    for step in list(program.steps.values()):
        if (found := attention(program, step)) is None:
            continue
        q, k, v, turned, scale, mask = found
        sees = work_out(mask)
        mask = program.add("reshape", "pred", (*q.shape[:-1], k.shape[-1 if turned else -2]), mask)
        if sees is None or (sees != sees[(0,) * (sees.ndim - 2)]).any():
            continue
        sees = sees[(0,) * (sees.ndim - 2)]
        tokens, keys = sees.shape
        size = -(-tokens // PIECES)
        pieces = []
        for start in range(0, tokens, size):
            stop = min(start + size, tokens)
            seen = np.flatnonzero(sees[start:stop].any(0))
            pieces.append((start, stop, seen[0], seen[-1] + 1) if len(seen) else None)
        if None in pieces:
            continue  # a whole piece sees nothing, and its answer is NaN
        work = sum((b - a) * (d - c) for a, b, c, d in pieces)
        if size < 16 or work > (1 - LEAST) * tokens * keys:
            continue
        axis, answers = step.shape.__len__() - 2, []
        for a, b, c, d in pieces:
            part = program.cut(q, axis, a, b), program.cut(k, axis + turned, c, d)
            hide = program.cut(program.cut(mask, axis, a, b), axis + 1, c, d)
            new = attend(program, *part, program.cut(v, axis, c, d), turned, scale, hide)
            answers.append(spoil(program, new, v, axis, c, d))
        rest = f"dimensions={{{axis}}}"
        new = program.add("concatenate", step.dtype, step.shape, *answers, rest=rest)
        program.replace(step, new)


def attend(program, q, k, v, turned, scale, mask):
    """softmax(q @ k * scale, where the mask hides scores) @ v. Is k turned, so (numbers, keys)?"""
    n = len(q.shape)
    shape = (*q.shape[:-1], v.shape[-2])
    x = multiply(program, q, k, n - 2 if turned else n - 1, q.dtype, shape)
    if scale is not None:
        x = program.add("multiply", x.dtype, shape, x, program.number(scale, x.dtype, shape))
    hidden = program.number("-inf", x.dtype, shape)
    x = program.add("select", x.dtype, shape, mask, x, hidden)
    top = program.reduce("maximum", x, "-inf", n - 1)
    top = program.spread(top, shape, range(n - 1))
    x = program.add("exponential", x.dtype, shape, program.add("subtract", x.dtype, shape, x, top))
    total = program.reduce("add", program.add("convert", "f32", shape, x), 0, n - 1)
    total = program.add("convert", x.dtype, shape[:-1], total)
    x = program.add("divide", x.dtype, shape, x, program.spread(total, shape, range(n - 1)))
    return multiply(program, x, v, n - 2, q.dtype, (*shape[:-1], v.shape[-1]))


def multiply(program, a, b, over, dtype, shape):
    n = len(a.shape)
    batch = ",".join(map(str, range(n - 2)))
    rest = f"lhs_batch_dims={{{batch}}}, lhs_contracting_dims={{{n - 1}}}, "
    rest += f"rhs_batch_dims={{{batch}}}, rhs_contracting_dims={{{over}}}"
    return program.add("dot", dtype, shape, a, b, rest=rest)


def spoil(program, answer, v, axis, start, stop):
    """An infinity or NaN in what we left out of v still counts: 0 times it is NaN."""
    shape, t = answer.shape, answer.dtype
    for a, b in ((0, start), (stop, v.shape[axis])):
        if a < b:
            rest = program.cut(v, axis, a, b)
            zero = program.add("multiply", t, rest.shape, rest, program.number(0, t, rest.shape))
            lost = program.reduce("add", zero, 0, axis)
            lost = program.spread(lost, shape, [i for i in range(len(shape)) if i != axis])
            answer = program.add("add", t, shape, answer, lost)
    return answer


# ---- recognising it


def attention(program, step):
    """(q, k, v, is k turned, scale or None, mask) if step is attention whose mask hides scores"""
    if not (weights := times(step)) or step.dtype not in ("f16", "f32", "bf16"):
        return None
    if weights[2] != len(step.shape) - 2 or inside(weights[0]).op != "divide":
        return None
    soft, v, _ = weights
    soft = inside(soft)
    power, total = soft.args[0], per_row(soft.args[1])
    if power.op != "exponential" or power.args[0].op != "subtract":
        return None
    x, top = power.args[0].args[0], per_row(power.args[0].args[1])
    if not reduces(program, total, "add", 0) or not reduces(program, top, "maximum", -np.inf):
        return None
    if through(total.args[0], "convert") is not power:
        return None
    if top.args[0] is not x or x.op != "select":
        return None
    mask, scores, fill = x.args
    hides = constant(scores) == -np.inf  # says which scores to hide, not which to keep
    if hides:
        scores, fill = fill, scores
    if constant(fill) != -np.inf:
        return None
    scale = None
    if scores.op in ("multiply", "divide"):
        scale = constant(scores.args[1])
        if scale is None or scale == 0:
            return None
        scale = scale if scores.op == "multiply" else 1 / scale
        scores = scores.args[0]
    if len(program.users(scores)) > 1:
        return None
    scores = inside(scores)
    if not (found := times(scores)) or len(program.users(scores)) > 1 or len(program.users(x)) > 2:
        return None
    q, k, over = found
    every = (q, k, v, scores, x, step)
    if len({a.dtype for a in every}) > 1 or len({a.shape[:-2] for a in (q, k, v, step)}) > 1:
        return None  # `attend` works in one type, and with the same batch and heads everywhere
    if hides:
        mask = program.add("not", "pred", mask.shape, mask)
    return q, k, v, over == len(q.shape) - 2, scale, mask


def times(step):
    """(a, b, the dimension of b that is summed) if step is a @ b, one table for each of a batch"""
    if step.op != "dot":
        return None
    n = len(step.shape)
    batch = tuple(range(n - 2))
    if n < 2 or step.dims("lhs_batch_dims") != batch or step.dims("rhs_batch_dims") != batch:
        return None
    over = step.dims("rhs_contracting_dims")
    if step.dims("lhs_contracting_dims") != (n - 1,) or len(over) != 1:
        return None
    return *step.args, over[0]


def inside(step):
    """The step before a reshape that only puts batch and heads together, or takes them apart."""
    while step.op == "reshape" and step.shape[-2:] == step.args[0].shape[-2:]:
        step = step.args[0]
    return step


def through(step, *ops):
    while step.op in ops:
        step = step.args[0]
    return step


def per_row(step):
    """The step behind it, if it repeats one number of each row along the whole row."""
    if step.op != "broadcast" or step.dims("dimensions") != tuple(range(len(step.shape) - 1)):
        return None
    return through(step.args[0], "convert", "reshape")


def reduces(program, step, how, start):
    """Is it a sum (or maximum) over the last dimension?"""
    if step is None or step.op != "reduce" or len(step.args) != 2:
        return False
    last = step.dims("dimensions") == (len(step.args[0].shape) - 1,)
    return last and constant(step.args[1]) == start and program.function(step) == how


def constant(step):
    """The number, if it is the same one everywhere."""
    step = through(step, "broadcast", "convert", "reshape")
    return float(step.inside) if step.op == "constant" and step.shape == () else None


# ---- working a mask out

TWO = dict(
    zip(
        "and or xor add subtract multiply maximum minimum".split(),
        [
            np.logical_and,
            np.logical_or,
            np.logical_xor,
            np.add,
            np.subtract,
            np.multiply,
        ]
        + [np.maximum, np.minimum],
        strict=True,
    )
)
COMPARE = dict(
    GE=np.greater_equal,
    GT=np.greater,
    LE=np.less_equal,
    LT=np.less,
    EQ=np.equal,
    NE=np.not_equal,
)
TYPES = dict(pred=bool, s32="i4", s64="i8", u32="u4", s8="i1", u8="u1", f32="f4", f16="f2")


def work_out(step, known=None):
    """The value of a step that depends on no input, or None."""
    known = {} if known is None else known
    if step not in known:
        known[step] = value(step, [work_out(a, known) for a in step.args])
    return known[step]


def value(step, args):
    if step.dtype not in TYPES or any(a is None for a in args):
        return None
    kind, shape = TYPES[step.dtype], step.shape
    if step.op == "constant" and shape == ():
        inside = {"true": 1, "false": 0}.get(step.inside, step.inside)
        return np.array(float(inside)).astype(kind)
    if step.op == "iota":
        axis = int(step.rest.split("iota_dimension=")[1].split(",")[0])
        line = np.arange(shape[axis]).reshape([-1 if i == axis else 1 for i in range(len(shape))])
        return np.broadcast_to(line, shape).astype(kind)
    if step.op == "broadcast":
        dims = step.dims("dimensions")
        sizes = [shape[i] if i in dims else 1 for i in range(len(shape))]
        return np.broadcast_to(args[0].reshape(sizes), shape)
    if step.op == "compare":
        return COMPARE[step.rest.split("direction=")[1][:2]](*args)
    if step.op in TWO and kind is bool or step.op in list(TWO)[3:]:
        return TWO[step.op](*args).astype(kind)
    if step.op == "abs":
        return np.abs(args[0])
    if step.op == "not" and kind is bool:
        return ~args[0]
    if step.op == "select":
        return np.where(*args)
    if step.op == "convert":
        return args[0].astype(kind)
    if step.op == "reshape":
        return args[0].reshape(shape)
    if step.op == "transpose":
        return args[0].transpose(step.dims("dimensions"))
    return None
