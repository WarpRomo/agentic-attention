"""Run attention with a sigmoid as one kernel, so the scores never go to memory.

Written out, `sigmoid(q @ k.T * scale + shift) @ v` is three kernels. Between them, a score for every
query and key is written to memory, read, written and read again, which takes longer than the math.
A sigmoid needs no other score of its row, so this kernel makes a small tile of scores, uses it on v
right away and forgets it. scale and shift are numbers, or tensors with one number per head.

If a fixed mask shows each query one unbroken stretch of keys (causal, windows, separate texts), the
kernel only visits those. But 0 times infinity is NaN, so a hidden infinity or NaN still counts:
heads and tiles of queries that have one visit every key. Other masks are left alone.
"""

import math
import operator
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import unset_fake_temporarily

from pytorch.compiler import call, load, shape, table, too_far, writes

skip_hidden = load(Path(__file__).with_name("skip_hidden.py"))
is_call, work_out, MATMUL = skip_hidden.is_call, skip_hidden.work_out, skip_hidden.MATMUL

CHIPS = ["CUDA"]
EXPONENT = {torch.half: 0x7C00, torch.bfloat16: 0x7F80}  # these bits are all 1 in infinity and NaN
MOST_HEADS = 65535  # in the whole batch: CUDA starts no more of them side by side
WIDEST = 256  # numbers per token that still fit in a tile
SIGMOID = ("sigmoid", torch.sigmoid, torch.nn.functional.sigmoid, torch.special.expit)
MUL = (operator.mul, torch.mul, "mul")
DIV = (operator.truediv, torch.div, "div")
ADD = (operator.add, torch.add, "add")
SUB = (operator.sub, torch.sub, "sub")


@triton.jit
def sigmoid_attention(
    Q, K, V, OUT, FIRST, LAST, ODD, SCALE, SHIFT,
    q_head, q_row, q_col, k_head, k_row, k_col, v_head, v_row, v_col,
    QUERIES: tl.constexpr, KEYS: tl.constexpr, DIM: tl.constexpr, WIDTH: tl.constexpr,
    DIM_TILE: tl.constexpr, WIDTH_TILE: tl.constexpr, Q_TILE: tl.constexpr, K_TILE: tl.constexpr,
    EXPONENT: tl.constexpr, REPLACES: tl.constexpr,
):  # fmt: skip
    head = tl.program_id(1)
    rows = tl.program_id(0) * Q_TILE + tl.arange(0, Q_TILE)
    dims, wide = tl.arange(0, DIM_TILE), tl.arange(0, WIDTH_TILE)
    real = rows < QUERIES
    q_at = head * q_head + rows[:, None] * q_row + dims[None, :] * q_col
    q = tl.load(Q + q_at, mask=real[:, None] & (dims[None, :] < DIM), other=0.0)
    scale, shift = tl.load(SCALE + head), tl.load(SHIFT + head)

    # Which keys: what these queries see, or all of them if a number is infinite or NaN
    first = tl.load(FIRST + rows, mask=real, other=KEYS)
    last = tl.load(LAST + rows, mask=real, other=0)
    odd_q = (q.to(tl.int16, bitcast=True) & EXPONENT) == EXPONENT
    odd = tl.max(tl.max(odd_q.to(tl.int32), 1), 0) > 0
    if ODD is not None:
        odd = odd | (tl.load(ODD + head) > 0)
    start = tl.where(odd, 0, tl.min(first, 0) // K_TILE * K_TILE)
    stop = tl.where(odd, KEYS, tl.max(last, 0))

    answer = tl.zeros([Q_TILE, WIDTH_TILE], dtype=tl.float32)
    for key in tl.range(start, stop, K_TILE):
        keys = key + tl.arange(0, K_TILE)
        there = keys < KEYS
        k_at = head * k_head + dims[:, None] * k_col + keys[None, :] * k_row
        k = tl.load(K + k_at, mask=(dims[:, None] < DIM) & there[None, :], other=0.0)
        v_at = head * v_head + keys[:, None] * v_row + wide[None, :] * v_col
        v = tl.load(V + v_at, mask=there[:, None] & (wide[None, :] < WIDTH), other=0.0)
        weights = tl.sigmoid(tl.dot(q, k) * scale + shift)
        sees = (keys[None, :] >= first[:, None]) & (keys[None, :] < last[:, None])
        if REPLACES:
            weights = tl.where(sees, weights, 0.0)
        else:
            weights = tl.where(there[None, :], weights * sees.to(tl.float32), 0.0)
        answer += tl.dot(weights.to(v.dtype), v)
    out_at = head * QUERIES * WIDTH + rows[:, None] * WIDTH + wide[None, :]
    inside = real[:, None] & (wide[None, :] < WIDTH)
    tl.store(OUT + out_at, answer.to(OUT.dtype.element_ty), mask=inside)


def attend(q, k, v, first, last, scale, shift, hides, replaces):
    """Flatten batch and heads, and launch the kernel."""
    out_shape = (*q.shape[:-1], v.shape[-1])
    q, k, v = (x.reshape(-1, *x.shape[-2:]) for x in (q, k, v))
    q, k, v = (x.contiguous() if 0 in x.stride() else x for x in (q, k, v))
    (heads, queries, dim), (_, keys, width) = q.shape, v.shape
    odd = None
    if hides:  # each of these is 0, or NaN
        odd = (k * 0).sum((1, 2)) + (v * 0).sum((1, 2)) + scale * 0 + shift * 0
        odd = odd.isfinite().logical_not().int()
    out = torch.empty(heads, queries, width, dtype=q.dtype, device=q.device)
    tiles = [max(16, triton.next_power_of_2(x)) for x in (dim, width)]
    grid = (triton.cdiv(queries, 64), heads)
    torch.library.wrap_triton(sigmoid_attention)[grid](
        q, k, v, out, first, last, odd, scale, shift, *q.stride(), *k.stride(), *v.stride(),
        queries, keys, dim, width, *tiles, 64, 64, EXPONENT[q.dtype], replaces, num_warps=4,
    )  # fmt: skip
    return out.view(out_shape)


def per_head(leading, device, start, steps):
    """One number per head: start, then each step (the name of an operator, a number or tensor)."""
    x = torch.full((*leading, 1, 1), start, dtype=torch.float, device=device)
    for name, by in steps:
        x = getattr(operator, name)(x, by.float() if isinstance(by, torch.Tensor) else by)
    return x.reshape(-1)


def is_per_head(x, leading):
    if not isinstance(x, torch.fx.Node):
        return isinstance(x, (int, float))
    value = x.meta.get("example_value")
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        return False
    sizes = (1,) * (len(leading) + 2 - value.ndim) + tuple(value.shape)
    return len(sizes) == len(leading) + 2 and all(
        a in (1, b) for a, b in zip(sizes, (*leading, 1, 1), strict=True)
    )


def scores_behind(n, leading):
    """Read n as `q @ k.T * scale + shift`. Returns (that matmul, steps of scale, steps of shift)"""
    scale, shift, sign, scaled = [], [], 1, False
    while is_call(n, *MUL, *DIV, *ADD, *SUB) and len(n.args) == 2 and not n.kwargs:
        if len(n.users) > 1:
            return None
        inner, by = n.args
        turned = not is_per_head(by, leading)
        if turned:
            inner, by = by, inner
        if not is_per_head(by, leading) or (turned and is_call(n, *DIV)):
            return None
        if is_call(n, *MUL, *DIV):
            scale.append(("mul" if is_call(n, *MUL) else "truediv", by))
            scaled = True
        elif scaled:
            return None  # a shift before the scale
        else:
            minus = is_call(n, *SUB) and not turned
            shift.append(("sub" if minus == (sign > 0) else "add", by))
            sign = -sign if is_call(n, *SUB) and turned else sign
        n = inner
    if not is_call(n, *MATMUL) or len(n.users) > 1:
        return None
    return n, [*scale, ("mul", sign)], shift


def mask_on(n):
    """Take the mask off `weights * mask`, or `masked_fill` with 0 after the sigmoid or -infinity
    before it. Returns (weights or scores, mask, is it what to hide, does it replace)"""
    if is_call(n, "masked_fill", torch.masked_fill) and len(n.args) == 3:
        return n.args[0], n.args[1], True, n.args[2]
    if is_call(n, *MUL) and len(n.args) == 2:
        for weights, mask in (n.args, n.args[::-1]):
            if is_call(weights, *SIGMOID) and isinstance(mask, torch.fx.Node):
                return weights, mask, False, None
    return n, None, False, None


def stretch(mask, hides, queries, keys):
    """The first key each query sees and the one after the last, or None if there are gaps."""
    if mask is None:
        mask = torch.ones(queries, keys, dtype=torch.bool, device="cuda")
    if mask.numel() != queries * keys or mask.shape[-2:] != (queries, keys):
        return None
    sees = mask.reshape(queries, keys) == (0 if hides else 1)
    if not (sees | (mask.reshape(queries, keys) == (1 if hides else 0))).all():
        return None  # not a mask of yes and no
    at = torch.arange(keys, device=mask.device)
    first = torch.where(sees, at, keys).amin(1)
    last = torch.where(sees, at + 1, 0).amax(1)
    if not torch.equal((at >= first[:, None]) & (at < last[:, None]), sees):
        return None
    return first.int(), last.int()


def find(n):
    """(q, k, v, scale, shift, mask, hides, replaces, the matmul of the scores) or None"""
    if not is_call(n, *MATMUL) or len(n.args) != 2 or n.kwargs:
        return None
    weights, mask, hides, fill = mask_on(n.args[0])
    if not is_call(weights, *SIGMOID) or len(weights.args) != 1 or (mask and fill not in (None, 0)):
        return None
    scores = weights.args[0]
    if mask is None:
        scores, mask, hides, fill = mask_on(scores)
        if mask is not None and fill != -float("inf"):
            return None
    if any(len(x.users) > 1 for x in (n.args[0], weights, weights.args[0])):
        return None  # somebody else needs them
    if not (found := scores_behind(scores, shape(n)[:-2])):
        return None
    dot, scale, shift = found
    turned = dot.args[1]
    if not is_call(turned, "transpose", torch.transpose) or len(turned.args) != 3:
        return None
    if {d % len(shape(turned)) - len(shape(turned)) for d in turned.args[1:]} != {-1, -2}:
        return None
    return dot.args[0], turned.args[0], n.args[1], scale, shift, mask, hides, fill is not None, dot


def fits(n, q, k, v):
    """Are the sizes and types ones the kernel can do?"""
    (*a, _, dim), (*b, keys, k_dim), (*c, v_keys, width) = shapes = [shape(x) for x in (q, k, v)]
    types = {x.meta["example_value"].dtype for x in (n, n.args[0], q, k, v)}
    return (
        all(isinstance(x, int) and x > 0 for s in shapes for x in s)
        and (a, dim, keys) == (b, k_dim, v_keys)
        and a == c
        and shape(n) == (*shapes[0][:-1], width)
        and max(dim, width) <= WIDEST
        and math.prod(a) <= MOST_HEADS
        and len(types) == 1
        and types <= set(EXPONENT)
        and q.meta["example_value"].device.type == "cuda"
        and not too_far(n, q, k, v)
    )


def graph(graph):
    for n in list(graph.nodes):
        if not (found := find(n)):
            continue
        q, k, v, scale, shift, mask, hides, replaces, dot = found
        nodes = list(graph.nodes)
        if not fits(n, q, k, v) or any(map(writes, nodes[nodes.index(dot) : nodes.index(n)])):
            continue  # or somebody changes q, k or v in between
        leading, queries, keys = shape(q)[:-2], shape(q)[-2], shape(k)[-2]
        with unset_fake_temporarily():
            seen = None if mask is None else work_out(mask)
            if mask is not None and seen is None:
                continue
            if not (ends := stretch(seen, hides, queries, keys)):
                continue
            hidden = bool((ends[1] - ends[0] < keys).any())
        with graph.inserting_before(n):
            ends = [table(graph, x) for x in ends]
            numbers = []
            for start, steps in ((1.0, scale), (0.0, shift)):
                if any(isinstance(by, torch.fx.Node) for _, by in steps):
                    numbers.append(call(graph, per_head, leading, "cuda", start, steps))
                else:
                    with unset_fake_temporarily():
                        ready = per_head(leading, "cuda", start, steps)
                    numbers.append(table(graph, ready))
            new = call(graph, attend, q, k, v, *ends, *numbers, hidden, replaces)
        n.replace_all_uses_with(new)
        graph.erase_node(n)
