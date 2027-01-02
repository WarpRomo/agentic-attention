"""Skip what a fixed mask hides, in ordinary attention code.

A causal or sliding-window mask hides most query-key pairs, but written-out attention computes them
all. So does the built-in attention when it gets a mask. PyTorch has a kernel that skips whole
blocks, FlexAttention, for code written for it. This pass works a mask out while compiling, if it
only depends on sizes, and calls that kernel. A plain causal mask goes to the built-in attention,
except in 32 bits, where one hidden infinity turns all of its answer into NaN.
"""

import operator

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.nn.attention.flex_attention import _apply_kernel_options, create_block_mask
from torch.nn.functional import scaled_dot_product_attention as builtin

from pytorch.compiler import call, chooses_attention, shape, table, writes, written

CHIPS = ["CUDA"]
LEAST = 0.25  # share of 128x128 blocks that the mask has to hide
SMALLEST = 16  # FlexAttention doesn't take fewer numbers per head
MOST_GAPS = 4  # stretches of keys that one query doesn't see
TYPES = (torch.half, torch.bfloat16, torch.float)
MATMUL = (operator.matmul, torch.matmul, "matmul")
CHANGES = ("rand", "normal", "bernoulli", "multinomial", "empty", "dropout", "new_empty", "set_")


def is_call(n, *targets):
    return isinstance(n, torch.fx.Node) and n.op.startswith("call") and n.target in targets


def name_of(n):
    return n.target if isinstance(n.target, str) else getattr(n.target, "__name__", "")


def behind(node):
    """Everything that a node is worked out from, and itself."""
    todo, seen = [node], set()
    while todo:
        if (n := todo.pop()) not in seen:
            seen.add(n)
            todo += n.all_input_nodes
    return seen


def work_out(node):
    """The value of a node that depends on no input. None if it does, or isn't the same each time."""
    steps = behind(node)
    for n in steps:
        if n.op not in ("call_function", "call_method") or "out" in n.kwargs:
            return None
        if any(word in name_of(n) for word in CHANGES):
            return None
    if any(behind(x) & steps for n in node.graph.nodes for x in written(n)):
        return None  # somebody writes into the mask, or into a part of it
    values = {}
    for n in node.graph.nodes:
        if n in steps:
            args = torch.fx.map_arg(n.args, values.get)
            kwargs = torch.fx.map_arg(n.kwargs, values.get)
            f = n.target if n.op == "call_function" else getattr(torch.Tensor, n.target)
            values[n] = f(*args, **kwargs)
    return values[node]


def has(n, count, *names):
    """Does this call have `count` arguments, and none by name except these?"""
    return len(n.args) == count and set(n.kwargs) <= set(names)


def written_out(n):
    """(q, k, v, scale, mask, hides) of softmax(q @ k.T * scale, where a mask hides scores) @ v"""
    if not is_call(n, *MATMUL) or not has(n, 2):
        return None
    soft = n.args[0]
    if not is_call(soft, "softmax", torch.softmax, torch.nn.functional.softmax):
        return None
    if not has(soft, 2, "_stacklevel") and not has(soft, 1, "dim", "_stacklevel"):
        return None  # it can also get a type
    dim = soft.args[1] if len(soft.args) > 1 else soft.kwargs.get("dim")
    fill = soft.args[0]
    if dim not in (-1, 3) or not is_call(fill, "masked_fill", torch.masked_fill):
        return None
    if not has(fill, 3) or fill.args[2] != -float("inf"):
        return None
    scores, scale = fill.args[0], 1.0
    if is_call(scores, operator.mul, operator.truediv, "mul", "div", torch.mul, torch.div):
        if not has(scores, 2) or not isinstance(by := scores.args[1], (int, float)):
            return None  # a division can also round
        if not 0 < by < float("inf"):
            return None
        scale = by if is_call(scores, operator.mul, "mul", torch.mul) else 1 / by
        scores = scores.args[0]
    if not is_call(scores, *MATMUL) or not has(scores, 2):
        return None
    turned = scores.args[1]
    if not is_call(turned, "transpose", torch.transpose) or not has(turned, 3):
        return None
    if set(turned.args[1:]) not in ({-1, -2}, {2, 3}):
        return None
    if any(len(x.users) > 1 for x in (soft, fill, fill.args[0], scores)):
        return None  # somebody else needs the scores
    return scores.args[0], turned.args[0], n.args[1], scale, fill.args[1], True


def with_mask(n):
    """The same for the built-in attention when it gets a mask of yes and no"""
    if not is_call(n, builtin, torch._C._nn.scaled_dot_product_attention) or len(n.args) != 3:
        return None
    if set(n.kwargs) - {"attn_mask", "scale"} or not isinstance(
        n.kwargs.get("attn_mask"), torch.fx.Node
    ):
        return None
    if (scale := n.kwargs.get("scale")) is None:
        dim = shape(n.args[0])[-1]
        scale = dim**-0.5 if isinstance(dim, int) and dim > 0 else None
    if not isinstance(scale, (int, float)) or scale <= 0:
        return None
    return *n.args, scale, n.kwargs["attn_mask"], False


def gaps(sees):
    """Where each stretch of keys that a query doesn't see starts, and where it ends. Queries with
    fewer stretches than others get empty ones. None if a query has too many."""
    keys = sees.shape[1]
    steps = torch.nn.functional.pad((~sees).int(), (1, 1)).diff(dim=1)
    at = torch.arange(keys + 1, device=sees.device)
    found = [torch.where(steps == way, at, keys).sort(1).values for way in (1, -1)]
    most = int((steps == 1).sum(1).max())
    return None if most > MOST_GAPS else [x[:, : max(most, 1)].contiguous() for x in found]


def one_stretch(starts, ends, keys):
    """The first key that each query sees and the one after the last, or None if there are gaps."""
    before, after = starts == 0, ends == keys
    if not (before | after).all():
        return None
    first = torch.where(before, ends, 0).amax(1, keepdim=True)
    return first, torch.where(after, starts, keys).amin(1, keepdim=True)


def graph(graph):
    if chooses_attention(graph):
        return
    for n in list(graph.nodes):
        if not (found := written_out(n) or with_mask(n)):
            continue
        q, k, v, scale, mask, hides = found
        qkv = q, k, v
        ours = behind(n) - set().union(*(behind(x) for x in (*qkv, mask)))
        nodes = list(graph.nodes)
        if any(map(writes, nodes[min(map(nodes.index, ours)) : nodes.index(n)])):
            continue  # somebody may change q or k after the scores were made
        shapes = [shape(x) for x in (q, k, v)]
        if (
            any(len(s) != 4 or not all(isinstance(x, int) and x > 0 for x in s) for s in shapes)
            or shapes[1] != shapes[2]
        ):
            continue
        if shapes[0][:2] != shapes[1][:2] or shapes[0][3] != shapes[1][3]:
            continue
        if shape(n) != (*shapes[0][:3], shapes[2][3]):
            continue  # the mask adds a dimension
        # Autocast can give the answer another type
        every = [x.meta["example_value"] for x in (n, *qkv)]
        kinds = {(x.device.type, x.dtype) for x in every}
        if len(kinds) > 1 or not kinds <= {("cuda", t) for t in TYPES}:
            continue
        with unset_fake_temporarily():
            sees = work_out(mask)
            if sees is None or sees.dtype != torch.bool or sees.ndim < 2:
                continue
            sees = (
                sees.reshape(sees.shape[-2:])
                if sees.numel() == sees.shape[-1] * sees.shape[-2]
                else sees
            )
            sees = ~sees if hides else sees
            if sees.shape != (shapes[0][2], shapes[1][2]) or not sees.any(1).all():
                continue  # a query that sees nothing gets NaN, and the other kernels give 0
            if (hole := gaps(sees)) is None:
                continue
            stretch = one_stretch(*hole, sees.shape[1])
            causal = sees.shape[0] == sees.shape[1] and torch.equal(
                sees, torch.ones_like(sees).tril()
            )
            easy = causal and not (hides and kinds == {("cuda", torch.float)})
            blocks = create_block_mask(
                lambda b, h, i, j: sees[i, j], None, None, *sees.shape, sees.device
            )
            used = blocks.kv_num_blocks.sum() + blocks.full_kv_num_blocks.sum()
            total = -(-sees.shape[0] // 128) * -(-sees.shape[1] // 128)
        if used > (1 - LEAST) * total or (not easy and shapes[0][3] < SMALLEST):
            continue
        with graph.inserting_before(n):
            if easy:
                new = call(graph, builtin, q, k, v, is_causal=True, scale=scale)
            else:
                new = flex(graph, n, qkv, scale, blocks, sees)
            if hides or not stretch:
                hole = [table(graph, x) for x in hole]
            if hides:
                new = call(graph, no_clean_key, new, k, *hole)
            ends = [table(graph, x) for x in stretch] if stretch else hole
            new = call(graph, spoil, new, q, k, v, hides, ends, bool(stretch))
        n.replace_all_uses_with(new)
        graph.erase_node(n)


def in_gaps(marks, starts, ends):
    """How many of the marked keys are in each of a query's gaps: (..., queries, gaps, numbers)"""
    before = torch.nn.functional.pad(marks.cumsum(-2, dtype=torch.int), (0, 0, 1, 0))
    return before[..., ends, :] - before[..., starts, :]


def spoil(answer, q, k, v, hides, ends, stretch):
    """Put back the NaNs that skipping loses, so bad numbers show up where they do in plain code.

    A hidden infinity or NaN in v still counts, because 0 times it is NaN. A query with one never
    gives a number. And the built-in attention adds its mask to the scores, so there a hidden score
    of infinity or NaN counts too. Written-out code replaces those.

    ends: the first key that each query sees and the one after the last, if it sees one stretch.
    Otherwise where its gaps start and end.
    """
    kind = answer.dtype
    bad, keys = ~v.isfinite(), v.shape[-2]
    if stretch:  # the first and the last bad key are enough to know
        at = torch.arange(keys, device=v.device)[:, None]
        hidden = torch.where(bad, at, keys).amin(-2, keepdim=True) < ends[0]
        hidden = hidden | (torch.where(bad, at, -1).amax(-2, keepdim=True) >= ends[1])
    else:
        hidden = (in_gaps(bad, *ends) > 0).any(-2)
    answer = torch.where(hidden, float("nan"), answer) + (q * 0).sum(-1, keepdim=True)
    if not hides:
        bad = torch.where(k.isfinite(), 0, k).sum(-2, keepdim=True)
        score = (q * bad).sum(-1, keepdim=True)  # 0 if all keys are fine
        answer = torch.where((score > 0) | score.isnan(), float("nan"), answer)
    return answer.to(kind)  # inside autocast, a sum has 32 bits


def no_clean_key(answer, k, starts, ends):
    """NaN for a query if each key it sees has an infinity or NaN, as in written-out code.

    The fast kernels can give 0 there.
    """
    clean = k.isfinite().all(-1, keepdim=True)
    seen = clean.sum(-2, keepdim=True) - in_gaps(clean, starts, ends).sum(-2)
    return torch.where(seen > 0, answer, float("nan"))


def flex(graph, like, qkv, scale, blocks, sees):
    """FlexAttention's own operation, the way torch.compile writes it into a graph."""

    def function(what, body):
        setattr(graph.owning_module, f"{what}_{like.name}", torch.fx.symbolic_trace(body))
        return graph.get_attr(f"{what}_{like.name}")

    score = function("score", lambda s, b, h, i, j: s)
    look = function("look", lambda b, h, i, j, sees: sees[i, j])
    parts = [table(graph, x) if isinstance(x, torch.Tensor) else x for x in blocks.as_tuple()[:-1]]
    options = _apply_kernel_options(*[x.meta["example_value"] for x in qkv], False, None, None)
    both = graph.call_function(
        torch.ops.higher_order.flex_attention,
        (*qkv, score, (*parts, look), scale, options, (), (table(graph, sees),)),
    )
    answer = graph.call_function(operator.getitem, (both, 0))
    answer.meta["example_value"] = like.meta["example_value"]
    return answer
