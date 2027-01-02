"""Run `x @ weights + bias`, and the GELU or ReLU after it, as one kernel without padded rows.

The matrix multiply itself already keeps the chip's matrix units busy, so this saves what is around
it. The library works in tiles of 64 rows, so 197 tokens cost as much as 256. Here the rows that are
left over get a smaller tile. The bias and the activation are added while a tile is still in
registers, so its numbers don't go to memory and back. They are still rounded to 16 bits wherever
PyTorch rounds them: in a deep model, other rounding can grow a lot.

If there is nothing to fuse and no padding to save, the library's kernel stays.
"""

import operator

import torch
import triton
import triton.language as tl

from pytorch.compiler import call, writes

CHIPS = ["CUDA"]
TILE = 64
TYPES = (torch.half, torch.bfloat16)
MATMUL = (operator.matmul, torch.matmul, "matmul")
LINEAR = (torch.nn.functional.linear, torch._C._nn.linear)
ADD = (operator.add, torch.add, "add")
GELU = (torch.nn.functional.gelu, torch._C._nn.gelu)
RELU = (torch.nn.functional.relu, torch.relu, "relu")


@triton.jit
def tile(
    X, W, BIAS, OUT, top, left, w_row, w_col,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, ACTIVATION: tl.constexpr,
    ROUND: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr, DEPTH: tl.constexpr,
):  # fmt: skip
    rows, cols, deep = top + tl.arange(0, ROWS), left + tl.arange(0, COLS), tl.arange(0, DEPTH)
    answer = tl.zeros([ROWS, COLS], dtype=tl.float32)
    for start in range(0, K, DEPTH):
        at = start + deep
        in_x, in_w = rows[:, None] < M, cols[None, :] < N
        if K % DEPTH != 0:
            in_x, in_w = in_x & (at[None, :] < K), in_w & (at[:, None] < K)
        x = tl.load(X + rows[:, None] * K + at[None, :], mask=in_x, other=0.0)
        w = tl.load(W + at[:, None] * w_row + cols[None, :] * w_col, mask=in_w, other=0.0)
        answer += tl.dot(x, w)
    small = OUT.dtype.element_ty
    if ROUND:
        answer = answer.to(small).to(tl.float32)
    if BIAS is not None:
        answer += tl.load(BIAS + cols, mask=cols < N, other=0.0)[None, :]
    if ACTIVATION > 0:
        answer = answer.to(small).to(tl.float32)
    if ACTIVATION == 1:
        answer = answer * 0.5 * (1 + tl.erf(answer * 0.7071067811865476))
    if ACTIVATION == 2:
        answer = tl.where(answer < 0, 0.0, answer)  # keeps NaN
    inside = (rows[:, None] < M) & (cols[None, :] < N)
    out_at = rows[:, None] * N + cols[None, :]
    tl.store(OUT + out_at, answer.to(small), mask=inside)


@triton.jit
def linear_kernel(
    X, W, BIAS, OUT, w_row, w_col,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, ACTIVATION: tl.constexpr,
    ROUND: tl.constexpr, FULL: tl.constexpr, ROWS: tl.constexpr, REST: tl.constexpr,
):  # fmt: skip
    across = tl.cdiv(N, 64)
    row, left = tl.program_id(0) // across, tl.program_id(0) % across * 64
    if row < FULL:
        tile(
            X,
            W,
            BIAS,
            OUT,
            row * ROWS,
            left,
            w_row,
            w_col,
            M,
            N,
            K,
            ACTIVATION,
            ROUND,
            ROWS,
            64,
            32,
        )
    else:
        tile(
            X,
            W,
            BIAS,
            OUT,
            FULL * ROWS,
            left,
            w_row,
            w_col,
            M,
            N,
            K,
            ACTIVATION,
            ROUND,
            REST,
            64,
            32,
        )


def split(count, size=TILE):
    """(full tiles, the size of a smaller one for what is left, or 0)"""
    full, rest = divmod(count, size)
    small = max(16, triton.next_power_of_2(rest)) if rest else 0
    return (full + 1, 0) if small == size else (full, small)


def linear(x, weights, bias, activation, turned, apart):
    """Flatten x to rows and launch the kernel. turned: weights are (out, in), as in nn.Linear.
    apart: PyTorch adds the bias in a step of its own, after rounding."""
    weights = weights.t() if turned else weights
    out_shape = (*x.shape[:-1], weights.shape[1])
    x = x.reshape(-1, x.shape[-1]).contiguous()
    weights = (
        weights if 1 in weights.stride() and 0 not in weights.stride() else weights.contiguous()
    )
    bias = None if bias is None else bias.contiguous()
    (rows, k), n = x.shape, weights.shape[1]
    out = torch.empty(rows, n, dtype=x.dtype, device=x.device)
    full, rest = split(rows)
    grid = ((full + (rest > 0)) * triton.cdiv(n, 64),)
    torch.library.wrap_triton(linear_kernel)[grid](
        x, weights, bias, out, *weights.stride(), rows, n, k, activation, apart, full, TILE, rest or 16,
        num_warps=4,
    )  # fmt: skip
    return out.view(out_shape)


def is_call(n, *targets):
    return isinstance(n, torch.fx.Node) and n.op.startswith("call") and n.target in targets


def product(n):
    """(x, weights, bias, turned) if n multiplies x with a matrix, or None"""
    if is_call(n, *MATMUL) and len(n.args) == 2 and not n.kwargs:
        found = (*n.args, None, False)
    elif is_call(n, *LINEAR) and len(n.args) in (2, 3) and not n.kwargs:
        found = (*n.args[:2], n.args[2] if len(n.args) == 3 else None, True)
    else:
        return None
    x, weights, bias, _ = found
    every = [n, x, weights] + ([] if bias is None else [bias])
    values = [y.meta.get("example_value") if isinstance(y, torch.fx.Node) else None for y in every]
    if not all(isinstance(v, torch.Tensor) and v.device.type == "cuda" for v in values):
        return None
    sizes = [s for v in values for s in v.shape]
    if not all(isinstance(s, int) and s > 0 for s in sizes) or len({v.dtype for v in values}) > 1:
        return None
    if values[0].dtype not in TYPES or values[1].ndim < 2 or values[2].ndim != 2:
        return None
    k, wide = values[1].shape[-1], values[0].shape[-1]
    if bias is not None and values[3].shape != (wide,):
        return None  # PyTorch also takes one number for all, or a row for each token
    rows = values[1].numel() // k
    if min(rows, k, wide) < 16 or max(rows * k, rows * wide, k * wide) >= 2**31:
        return None
    return found


def only_user(n):
    return next(iter(n.users)) if len(n.users) == 1 else None


def bias_of(n, wide, dtype):
    """What n adds to its other input, if that is one number per column"""
    if is_call(n, *ADD) and len(n.args) == 2 and not n.kwargs:
        for by in n.args:
            value = by.meta.get("example_value") if isinstance(by, torch.fx.Node) else None
            if isinstance(value, torch.Tensor) and value.shape == (wide,) and value.dtype == dtype:
                return by if value.device.type == "cuda" else None
    return None


def graph(graph):
    for n in list(graph.nodes):
        if not (found := product(n)):
            continue
        x, weights, bias, turned = found
        apart = False
        last, activation, value = n, 0, n.meta["example_value"]
        after = only_user(last)
        if bias is None and (by := bias_of(after, value.shape[-1], value.dtype)):
            bias, last, after = by, after, only_user(after)
            apart = value.ndim > 2  # PyTorch puts a table times a table, plus a bias, in one step
        plain = not after or len(after.args) != 1
        if not plain and is_call(after, *GELU) and after.kwargs in ({}, {"approximate": "none"}):
            last, activation = after, 1
        elif not plain and is_call(after, *RELU) and not after.kwargs:
            last, activation = after, 2
        rows = value.numel() // value.shape[-1]
        if bias is None and not activation and not split(rows)[1]:
            continue
        nodes = list(graph.nodes)
        if any(map(writes, nodes[nodes.index(n) : nodes.index(last)])):
            continue  # somebody may change x or the weights in between
        with graph.inserting_before(last):
            new = call(graph, linear, x, weights, bias, activation, turned, apart)
        last.replace_all_uses_with(new)
        graph.erase_node(last)
