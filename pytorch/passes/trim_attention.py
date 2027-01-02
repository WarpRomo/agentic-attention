"""Run the built-in attention without padding, for short inputs.

PyTorch's fast attention works in tiles of 128 tokens, so 197 tokens cost as much as 256, and 257 as
much as 384, for queries and for keys. This kernel has tiles of 64, and a smaller one for what is
left over. It is only used where that saves enough. Long inputs stay with PyTorch.

It also reads q, k and v wherever they are in memory. If the next step swaps heads and tokens, as it
usually does, the heads of a token are put next to each other right away. So nothing has to be
copied before or after.
"""

from pathlib import Path

import torch
import triton
import triton.language as tl

from pytorch.compiler import call, chooses_attention, load, shape, too_far

fuse_linear = load(Path(__file__).with_name("fuse_linear.py"))
is_call, split, TYPES = fuse_linear.is_call, fuse_linear.split, fuse_linear.TYPES
only_user = fuse_linear.only_user

CHIPS = ["CUDA"]
MOST_HEADS = 65535  # in the whole batch: CUDA starts no more of them side by side
SAVES = 1.2  # PyTorch's padded work has to be this many times ours
FLATTENS = (torch.reshape, torch.flatten, "reshape", "flatten")
ATTENTION = (torch.nn.functional.scaled_dot_product_attention,)


@triton.jit
def look(
    q, K, V, answer, best, total, start, k_row, v_row,
    KEYS: tl.constexpr, DIM: tl.constexpr, DIM_TILE: tl.constexpr, SCALE: tl.constexpr,
    K_TILE: tl.constexpr,
):  # fmt: skip
    """Add one tile of keys to the answer. The softmax is kept relative to the best score so far."""
    keys, dims = start + tl.arange(0, K_TILE), tl.arange(0, DIM_TILE)
    there, real = keys < KEYS, dims < DIM
    k = tl.load(
        K + dims[:, None] + keys[None, :] * k_row, mask=real[:, None] & there[None, :], other=0.0
    )
    v = tl.load(
        V + keys[:, None] * v_row + dims[None, :], mask=there[:, None] & real[None, :], other=0.0
    )
    scores = tl.where(there[None, :], tl.dot(q, k) * SCALE, -float("inf"))
    new = tl.maximum(best, tl.max(scores, 1))
    weights, fade = tl.exp(scores - new[:, None]), tl.exp(best - new)
    answer = answer * fade[:, None] + tl.dot(weights.to(v.dtype), v)
    return answer, new, total * fade + tl.sum(weights, 1)


@triton.jit
def some_queries(
    Q, K, V, OUT, top, q_row, k_row, v_row, out_row,
    QUERIES: tl.constexpr, KEYS: tl.constexpr, DIM: tl.constexpr, DIM_TILE: tl.constexpr,
    SCALE: tl.constexpr, K_FULL: tl.constexpr, K_REST: tl.constexpr, Q_TILE: tl.constexpr,
):  # fmt: skip
    rows, dims = top + tl.arange(0, Q_TILE), tl.arange(0, DIM_TILE)
    inside = (rows[:, None] < QUERIES) & (dims[None, :] < DIM)
    q = tl.load(Q + rows[:, None] * q_row + dims[None, :], mask=inside, other=0.0)
    answer = tl.zeros([Q_TILE, DIM_TILE], dtype=tl.float32)
    best = tl.full([Q_TILE], -3.4e38, tl.float32)  # finite, so scores of -infinity weigh 0
    total = tl.zeros([Q_TILE], dtype=tl.float32)
    for i in range(0, K_FULL):
        answer, best, total = look(
            q, K, V, answer, best, total, i * 64, k_row, v_row, KEYS, DIM, DIM_TILE, SCALE, 64
        )
    if K_REST > 0:
        answer, best, total = look(
            q, K, V, answer, best, total, K_FULL * 64, k_row, v_row,
            KEYS, DIM, DIM_TILE, SCALE, K_REST,
        )  # fmt: skip
    total = tl.where(total == 0, 1.0, total)  # all scores -infinity: PyTorch says 0, not NaN
    answer = (answer / total[:, None]).to(OUT.dtype.element_ty)
    tl.store(OUT + rows[:, None] * out_row + dims[None, :], answer, mask=inside)


@triton.jit
def attention_kernel(
    Q, K, V, OUT, q_batch, q_head, q_row, k_batch, k_head, k_row, v_batch, v_head, v_row,
    out_head, out_row, HEADS: tl.constexpr, QUERIES: tl.constexpr, KEYS: tl.constexpr, DIM: tl.constexpr,
    DIM_TILE: tl.constexpr, SCALE: tl.constexpr, FULL: tl.constexpr, REST: tl.constexpr,
    K_FULL: tl.constexpr, K_REST: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0)
    batch, head = tl.program_id(1) // HEADS, tl.program_id(1) % HEADS
    Q += batch * q_batch + head * q_head
    K += batch * k_batch + head * k_head
    V += batch * v_batch + head * v_head
    OUT += batch * HEADS * QUERIES * DIM + head * out_head
    if row < FULL:
        some_queries(
            Q, K, V, OUT, row * 64, q_row, k_row, v_row, out_row,
            QUERIES, KEYS, DIM, DIM_TILE, SCALE, K_FULL, K_REST, 64,
        )  # fmt: skip
    else:
        some_queries(
            Q, K, V, OUT, FULL * 64, q_row, k_row, v_row, out_row,
            QUERIES, KEYS, DIM, DIM_TILE, SCALE, K_FULL, K_REST, REST,
        )  # fmt: skip


def attend(q, k, v, scale, swapped):
    """swapped: put the heads of a token next to each other in memory"""
    q, k, v = (
        x if x.stride(-1) == 1 and 0 not in x.stride() else x.contiguous() for x in (q, k, v)
    )
    (batch, heads, queries, dim), keys = q.shape, k.shape[2]
    out = torch.empty(batch, heads, queries, dim, dtype=q.dtype, device=q.device)
    if swapped:
        out = out.view(batch, queries, heads, dim).transpose(1, 2)
    (full, rest), (k_full, k_rest) = split(queries), split(keys)
    torch.library.wrap_triton(attention_kernel)[(full + (rest > 0), batch * heads)](
        q, k, v, out, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3],
        *out.stride()[1:3], heads, queries, keys, dim, max(16, triton.next_power_of_2(dim)), scale,
        full, rest or 16, k_full, k_rest, num_warps=4, num_stages=2,
    )  # fmt: skip
    return out


def padded(count):
    full, rest = split(count)
    return full * 64 + rest


def fits(q, k, v):
    """Are the sizes and types ones the kernel can do, and does it save enough?"""
    values = [x.meta["example_value"] for x in (q, k, v)]
    if any(x.ndim != 4 or x.device.type != "cuda" or x.dtype not in TYPES for x in values):
        return False
    (*lead, queries, dim), keys = shape(q), shape(k)[2]
    if not all(isinstance(s, int) and s > 0 for x in values for s in x.shape):
        return False
    if too_far(q, k, v) or lead[0] * lead[1] > MOST_HEADS:
        return False
    if shape(k) != shape(v) or shape(k) != (*lead, keys, dim) or len({x.dtype for x in values}) > 1:
        return False
    theirs = triton.cdiv(queries, 128) * triton.cdiv(keys, 128) * 128 * 128
    enough = theirs >= SAVES * padded(queries) * padded(keys)
    return enough and min(queries, keys, dim) >= 16 and dim <= 128


def swaps(n):
    """Does this step only swap heads and tokens, and the only one after it put each token's heads
    into one row? PyTorch copies there. Anything else may count on its order in memory."""
    swapped = is_call(n, torch.transpose, "transpose") and set(n.args[1:]) in ({1, 2}, {-3, -2})
    if not swapped or not (after := only_user(n)):
        return False
    if is_call(after, "contiguous"):
        return len(after.args) == 1 and not after.kwargs
    batch, tokens, heads, dim = shape(n)
    return is_call(after, *FLATTENS) and shape(after) == (batch, tokens, heads * dim)


def graph(graph):
    if chooses_attention(graph):
        return
    for n in list(graph.nodes):
        if not is_call(n, *ATTENTION) or len(n.args) != 3 or set(n.kwargs) - {"scale"}:
            continue
        if not fits(*n.args):
            continue
        if (scale := n.kwargs.get("scale")) is None:
            scale = shape(n.args[0])[-1] ** -0.5
        if not isinstance(scale, (int, float)) or not 0 < scale < float("inf"):
            continue
        if n.meta["example_value"].dtype != n.args[0].meta["example_value"].dtype:
            continue  # inside autocast the answer gets another type
        with graph.inserting_before(n):
            after = only_user(n)
            new = call(graph, attend, *n.args, float(scale), bool(after and swaps(after)))
        n.replace_all_uses_with(new)
        graph.erase_node(n)
