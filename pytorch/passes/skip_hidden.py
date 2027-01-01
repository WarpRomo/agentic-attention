"""Skip what a fixed mask hides, in ordinary attention code.

A causal or sliding-window mask hides most query-key pairs, but written-out attention computes them
all. So does the built-in attention when it gets a mask. PyTorch has a kernel that skips whole
blocks, FlexAttention, for code written for it. This pass works a mask out while compiling, if it
only depends on sizes, and calls that kernel. A plain causal mask goes to the built-in attention,
except in 32 bits, where one hidden infinity turns all of its answer into NaN.

One case is left where the answer can differ: if the same number of v is infinite in several tokens,
and a query sees some of those and not others, it can be infinity where plain code gives NaN.
"""

import operator

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.nn.attention.flex_attention import _apply_kernel_options, create_block_mask
from torch.nn.functional import scaled_dot_product_attention as builtin

from pytorch.compiler import call, shape, table, writes

CHIPS = ["CUDA"]
LEAST = 0.25  # share of 128x128 blocks that the mask has to hide
SMALLEST = 16  # FlexAttention doesn't take fewer numbers per head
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
    if any(writes(n) and behind(n.args[0]) & steps for n in node.graph.nodes):
        return None  # somebody writes into the mask, or into a part of it
    values = {}
    for n in node.graph.nodes:
        if n in steps:
            args = torch.fx.map_arg(n.args, values.get)
            kwargs = torch.fx.map_arg(n.kwargs, values.get)
            f = n.target if n.op == "call_function" else getattr(torch.Tensor, n.target)
            values[n] = f(*args, **kwargs)
    return values[node]


def written_out(n):
    """(q, k, v, scale, mask, hides) of softmax(q @ k.T * scale, where a mask hides scores) @ v"""
    if not is_call(n, *MATMUL) or not is_call(
        n.args[0], "softmax", torch.softmax, torch.nn.functional.softmax
    ):
        return None
    soft = n.args[0]
    dim = soft.kwargs.get("dim", soft.args[1] if len(soft.args) > 1 else None)
    fill = soft.args[0]
    if (
        dim not in (-1, 3)
        or "dtype" in soft.kwargs
        or not is_call(fill, "masked_fill", torch.masked_fill)
    ):
        return None
    if len(fill.args) != 3 or fill.args[2] != -float("inf"):
        return None
    scores, scale = fill.args[0], 1.0
    if is_call(scores, operator.mul, operator.truediv, "mul", "div", torch.mul, torch.div):
        if not isinstance(by := scores.args[1], (int, float)):
            return None
        scale = by if is_call(scores, operator.mul, "mul", torch.mul) else 1 / by
        scores = scores.args[0]
    if not is_call(scores, *MATMUL) or not is_call(
        turned := scores.args[1], "transpose", torch.transpose
    ):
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
        scale = shape(n.args[0])[-1] ** -0.5
    if not isinstance(scale, (int, float)) or scale <= 0:
        return None
    return *n.args, scale, n.kwargs["attn_mask"], False


def graph(graph):
    for n in list(graph.nodes):
        if not (found := written_out(n) or with_mask(n)):
            continue
        q, k, v, scale, mask, hides = found
        qkv = q, k, v
        shapes = [shape(x) for x in (q, k, v)]
        if (
            any(len(s) != 4 or not all(isinstance(x, int) for x in s) for s in shapes)
            or shapes[1] != shapes[2]
        ):
            continue
        if shapes[0][:2] != shapes[1][:2] or shapes[0][3] != shapes[1][3]:
            continue
        kinds = {(x.meta["example_value"].device.type, x.meta["example_value"].dtype) for x in qkv}
        if len(kinds) > 1 or not kinds <= {("cuda", t) for t in TYPES}:
            continue
        with unset_fake_temporarily():
            sees = work_out(mask)
            if sees is None or sees.dtype != torch.bool:
                continue
            sees = (
                sees.reshape(sees.shape[-2:])
                if sees.numel() == sees.shape[-1] * sees.shape[-2]
                else sees
            )
            sees = ~sees if hides else sees
            if sees.shape != (shapes[0][2], shapes[1][2]) or not sees.any(1).all():
                continue  # a query that sees nothing gets NaN, and the other kernels give 0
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
            if hides:
                seen = None if causal else table(graph, sees.T.to(v.meta["example_value"].dtype))
                new = call(graph, no_clean_key, new, k, seen)
            new = call(graph, spoil, new, q, k, v, hides)
        n.replace_all_uses_with(new)
        graph.erase_node(n)


def spoil(answer, q, k, v, hides):
    """Put back the NaNs that skipping loses, so bad numbers show up where they do in plain code.

    A hidden infinity or NaN in v still counts, because 0 times it is NaN. A query with one never
    gives a number. And the built-in attention adds its mask to the scores, so there a hidden score
    of infinity or NaN counts too. Written-out code replaces those.
    """
    hidden = torch.where(answer.isfinite(), (v * 0).sum(-2, keepdim=True), 0)
    answer = answer + hidden + (q * 0).sum(-1, keepdim=True)
    if not hides:
        bad = torch.where(k.isfinite(), 0, k).sum(-2, keepdim=True)
        score = (q * bad).sum(-1, keepdim=True)  # 0 if all keys are fine
        answer = torch.where((score > 0) | score.isnan(), float("nan"), answer)
    return answer


def no_clean_key(answer, k, seen):
    """NaN for a query if each key it sees has an infinity or NaN, as in written-out code.

    The fast kernels can give 0 there. seen says which keys a query sees, or None if it's causal.
    """
    clean = k.isfinite().all(-1, keepdim=True)
    if seen is None:
        count = clean.cumsum(-2)
    else:
        count = (clean.to(k.dtype).transpose(-1, -2) @ seen).transpose(-1, -2)
    return torch.where(count > 0, answer, float("nan"))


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
