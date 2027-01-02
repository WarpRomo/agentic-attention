"""Check that passes keep the answers right. A change must pass all of this before it's timed.

    python pytorch/checks.py                 every check, with 40 random programs
    python pytorch/checks.py --random 200    more random programs, --seed picks which

Every answer is compared with the exact one, worked out in 64 bits without torch.compile, and with
PyTorch's own in the program's precision. judging.py says what counts as right. The plain code sets
the bar, and where torch.compile alone is further off than that, torch.compile does.

Most checks here also want the passes to leave other code alone: masks that depend on the input,
random masks, scores that somebody else reads, and so on.
"""

import collections
import importlib
import operator
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import embedding, gelu, normalize, relu, silu
from torch.nn.functional import linear as torch_linear
from torch.nn.functional import scaled_dot_product_attention as builtin
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map

sys.path.append(str(Path(__file__).resolve().parent.parent))
import compiler  # noqa: E402
import parts  # noqa: E402
import programs  # noqa: E402
from judging import wrong, wrong_row  # noqa: E402
from parts import PlainCrashed, command_line, one_part  # noqa: E402
from programs import ones, scores_of, window_mask  # noqa: E402

KINDS = [
    "normal",
    "large",
    "huge",
    "infinity",
    "nan",
    "zeros",
    "infinity in v",
    "nan in v",
]
KINDS += [
    "infinity in k",
    "near the limit",
]  # some scores fit in 16 bits, and some are just too large
BIG = {"large": 20, "near the limit": 75, "huge": 200}
FLOATS = (torch.half, torch.float, torch.bfloat16)
INF = float("inf")
DRAWS = 4  # with large numbers, rounding can flip which key wins, so we judge a few draws together
used = collections.Counter()  # in how many checks each pass changed something
torch.set_grad_enabled(False)


def answer(program, args, types=None):
    """All numbers of the answer, in one row. Its type goes into the list `types`."""
    out = program(*[a.clone() if isinstance(a, torch.Tensor) else a for a in args])
    if types is not None:
        types.append((out[0] if isinstance(out, tuple) else out).dtype)
    return torch.cat([p.flatten().double() for p in (out if isinstance(out, tuple) else (out,))])


def compare(fn, make, passes, noisy=False):
    """What is wrong with the answers, or None."""
    torch._dynamo.reset()
    draws, changed, types = [make(i) for i in range(DRAWS if noisy else 1)], [], []
    wide = [[a.double() if is_float(a) else a for a in args] for args in draws]
    try:
        plain = torch.cat([answer(fn, args) for args in draws])
        exact = torch.cat([answer(fn, args) for args in wide])
        if fn in LINEAR:
            rounded = exact.to(draws[0][0].dtype).double()
            plain = library_right(fn, draws, plain, rounded)
        length = fn(*(a.clone() if isinstance(a, torch.Tensor) else a for a in draws[0]))
        dtype = (length[0] if isinstance(length, tuple) else length).dtype
        length = length.shape[-1] if isinstance(length, torch.Tensor) and length.ndim else None
    except Exception as problem:
        raise PlainCrashed(f"{type(problem).__name__}: {str(problem)[-300:]}") from problem

    def ours_with(these):
        program = compiler.compile(compiler.fresh(fn), these, strict=True)
        found = []
        for args in draws:
            found.append(answer(program, args, types))
            changed.extend(compiler.fired)
        return torch.cat(found)

    problem = judge(ours_with(passes), plain, exact, length, noisy, dtype)
    used.update(set(changed))
    if changed and types[-1] != dtype:
        return f"the answer's type is {types[-1]} and should be {dtype}"
    if problem and not changed:
        return None  # no pass did anything, so this is torch.compile's own
    if problem:
        torch._dynamo.reset()
        problem = judge(ours_with(passes), ours_with([]), exact, length, noisy, dtype)
    return problem


def is_float(a):
    return isinstance(a, torch.Tensor) and a.dtype in FLOATS


class EachStep(TorchDispatchMode):
    """Every step exactly, and then rounded to the type that the program has there."""

    def __torch_dispatch__(self, step, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = step(*args, **kwargs)
        small = isinstance(out, torch.Tensor) and out.dtype in (
            torch.half,
            torch.bfloat16,
        )
        if not small or step.is_view or step._schema.is_mutable:
            return out
        wide = tree_map(lambda a: a.double() if is_float(a) else a, (args, kwargs))
        exact = step(*wide[0], **wide[1])
        return exact.to(out.dtype) if exact.dtype == torch.double else out


def library_right(fn, draws, plain, exact):
    """plain, but with what the same steps really give where NVIDIA's library gets it wrong.

    With few rows and numbers near the limit of 16 bits, its matrix multiply can give NaN or an
    infinity of the wrong sign, where the answer is a number.
    """
    with EachStep():
        steps = torch.cat([answer(fn, args) for args in draws])
    kinds = [torch.stack([x.isnan(), x == INF, x == -INF]) for x in (plain, exact, steps)]
    lost = (kinds[0] != kinds[1]).any(0) & (kinds[0] != kinds[2]).any(0)
    return torch.where(lost, steps, plain)


def judge(ours, plain, exact, length, noisy, dtype):
    rounded = exact.to(dtype).double()
    exact = torch.where(rounded.isinf(), rounded, exact)  # too large for this type: infinity
    found = [x.float().cpu().numpy() for x in (ours, plain, exact)]
    problem = wrong(*found)
    return problem or (wrong_row(*found, length) if length and not noisy else None)


def tensors(shapes, kind="normal", seed=0, dtype=torch.half):
    """Inputs of one kind. Bad values in v sit near the end, where most masks hide them."""
    seeds = seed if isinstance(seed, list) else [seed]
    values = [np.random.default_rng([*seeds, i]).normal(size=s) for i, s in enumerate(shapes)]
    if kind in BIG:
        values = [v * BIG[kind] for v in values]
    elif kind == "infinity":
        values[0].flat[3], values[1].flat[5] = np.inf, -np.inf
    elif kind == "nan":
        values[1].flat[7] = np.nan
    elif kind == "zeros":
        values = [v * 0 for v in values]
    elif kind == "infinity in k":  # some tokens see no other keys, and then they get NaN
        half = shapes[1][-2] // 2
        values[1][..., :4, 0] = values[1][..., -half:, 0] = -np.inf
    elif kind.endswith("in v"):  # 0 * infinity is NaN, so skipping masked work could hide it
        values[2][..., -min(5, shapes[2][-2]), 0] = np.inf if "infinity" in kind else np.nan
    return [torch.from_numpy(v).to(programs.DEVICE, dtype) for v in values]


# ---- masks. skips says whether most of it is hidden, and the same for every input


def both_sides(q, k):
    at, to = (torch.arange(x.shape[-2], device=q.device) for x in (q, k))
    return (at[:, None] - to[None]).abs() < 100


def only_the_start(q, k):
    return ones(q, k).tril() & (torch.arange(k.shape[-2], device=q.device) < 130)


def blocks_of_text(q, k):
    """A few texts in one input, which don't see each other."""
    at, to = (torch.arange(x.shape[-2], device=q.device) // 150 for x in (q, k))
    return at[:, None] == to[None]


def one_far_token(q, k):
    mask = window_mask(q, k, 100)
    mask[:, 0] = True
    return mask


def changed_later(q, k):
    mask = ones(q, k).tril()
    mask[:, 5:9] = False
    mask[:, 0] = True
    return mask


def changed_in_part(q, k):
    """Writes into a piece of the mask, which is the same memory."""
    mask = window_mask(q, k, 100)
    mask[:, :1].fill_(True)
    return mask


def sees_nothing(q, k):
    return ones(q, k).tril(-1)


def depends_on_q(q, k):
    return window_mask(q, k, 50) | (q[0, 0, :, :1] > 2)


def by_chance(q, k):
    """Every call hides others, so nothing may be worked out ahead. Equal for two calls in a row
    only because of the seed, which the program sets itself."""
    torch.manual_seed(int(q.shape[-2]))
    return (torch.rand(q.shape[-2], k.shape[-2], device=q.device) < 0.3) | ones(q, k).tril(0)


MASKS = {
    f.__name__.replace("_", " "): f
    for f in (both_sides, only_the_start, blocks_of_text, one_far_token, changed_later)
}
LEFT_ALONE = {
    f.__name__.replace("_", " "): f for f in (sees_nothing, depends_on_q, changed_in_part)
}


def causal_mask(q, k):
    return ones(q, k).tril()


def hidden(q, k, v, mask):
    return scores_of(q, k).masked_fill(~mask(q, k), -float("inf")).softmax(-1) @ v


def hidden_with_where(q, k, v, mask):
    return torch.where(mask(q, k), scores_of(q, k), -float("inf")).softmax(-1) @ v


def added(q, k, v, mask):
    hide = torch.zeros_like(mask(q, k), dtype=q.dtype).masked_fill(~mask(q, k), -float("inf"))
    return (scores_of(q, k) + hide).softmax(-1) @ v


def given(q, k, v, mask):
    return builtin(q, k, v, attn_mask=mask(q, k))


def switched_off(q, k, v, mask):
    """Like attention with a sigmoid: what is hidden counts as 0."""
    return ((scores_of(q, k) - 4).sigmoid() * mask(q, k)) @ v


WRITTEN = (hidden, hidden_with_where, added, given, switched_off)


# ---- code that looks like attention and isn't quite


def reads_the_weights(q, k, v):
    weights = scores_of(q, k).masked_fill(~window_mask(q, k, 100), -float("inf")).softmax(-1)
    return weights @ v, weights.sum(-2)


def reads_the_scores(q, k, v):
    scores = scores_of(q, k)
    return scores.sigmoid() @ v, scores.amax(-1)


def other_way(q, k, v):
    """The softmax goes over the queries."""
    return scores_of(q, k).softmax(-2) @ v


def sigmoid_twice(q, k, v):
    return scores_of(q, k).sigmoid().sigmoid() @ v


def sigmoid_of_minus(q, k, v):
    return (1.0 - scores_of(q, k)).sigmoid() @ v


def sigmoid_learned(q, k, v):
    """A scale and a shift per head, as in models that use it."""
    heads = torch.arange(q.shape[1], device=q.device, dtype=q.dtype).view(1, -1, 1, 1)
    return (scores_of(q, k) * (1 + heads / 8) - heads).sigmoid() @ v


def filled_before(q, k, v, mask):
    """A score of minus infinity is a weight of 0."""
    return (scores_of(q, k) + 2.0).masked_fill(~mask(q, k), -float("inf")).sigmoid() @ v


def filled_after(q, k, v, mask):
    return (4.0 - scores_of(q, k)).sigmoid().masked_fill(~mask(q, k), 0.0) @ v


def sigmoid_changed(q, k, v):
    """The scores come from the keys as they were before the change."""
    k = k + 1
    scores = scores_of(q, k)
    k.mul_(0.5)
    return scores.sigmoid() @ (v + k.mean(-2, keepdim=True))


def sigmoid_values_changed(q, k, v):
    v = v + 1
    weights = scores_of(q, k).sigmoid()
    v[..., 3:, :] = 0
    return weights @ v


def sigmoid_shared(q, k, v):
    share = q.shape[1] // k.shape[1]
    k, v = (x.repeat_interleave(share, 1) for x in (k, v))
    return programs.sigmoid(q, k, v)


def sigmoid_flat(q, k, v):
    """Three dimensions: heads and batch are one."""
    q, k, v = (x.flatten(0, 1) for x in (q, k, v))
    return programs.sigmoid(q, k, v)


def sigmoid_twisted(q, k, v):
    """Inputs as most models have them: tokens before heads in memory."""
    q, k, v = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k, v))
    return programs.sigmoid(q, k, v)


def in_a_layer(q, k, v):
    """More than one attention in a program, and work around it."""
    x = programs.sigmoid(q, k, v) + v.mean(-2, keepdim=True)
    return programs.causal(x, k, v) * 0.5 + x


def from_outside(q, k, v, mask, way=hidden):
    """The mask is an input, so the next one can be different."""
    return way(q, k, v, lambda q, k: mask)


def per_head(q, k):
    """Every head sees further back than the one before."""
    far = 40 * (1 + torch.arange(q.shape[1], device=q.device)).view(-1, 1, 1)
    at, to = (torch.arange(x.shape[-2], device=q.device) for x in (q, k))
    return (at[:, None] >= to) & (at[:, None] - to < far)


def grouped_window(q, k, v):
    share = q.shape[1] // k.shape[1]
    return hidden(q, *(x.repeat_interleave(share, 1) for x in (k, v)), window_mask)


def unusual_scale(q, k, v):
    scores = q @ k.transpose(-2, -1) / 3.0
    return torch.softmax(scores.masked_fill(~window_mask(q, k), -float("inf")), dim=3) @ v


def window_changed(q, k, v, change):
    """Something is written into after the scores are made. Plain code doesn't look at it again."""
    q, k = q + 0, k + 0
    scores = scores_of(q, k)
    change(q, k)
    return scores.masked_fill(~window_mask(q, k, 100), -float("inf")).softmax(-1) @ v


CHANGED = {
    "q, in place": lambda q, k: q.mul_(2),
    "k, in place": lambda q, k: relu(k, inplace=True),
    "k, as out": lambda q, k: torch.add(k, 1, out=k),
    "k, in part": lambda q, k: k[:, :, 5:9].fill_(0),
    "k, by its operator": lambda q, k: torch.ops.aten.mul_.Scalar(k, 2),
}


def under_autocast(q, k, v, mask, way, to):
    with torch.autocast("cuda", to):
        return way(q, k, v, mask)


def rounded_down(q, k, v):
    scores = torch.div(q @ k.transpose(-2, -1), 2.0, rounding_mode="floor")
    return scores.masked_fill(~causal_mask(q, k), -float("inf")).softmax(-1) @ v


def times_scale(q, k, v, scale):
    scores = q @ k.transpose(-2, -1) * scale
    return scores.masked_fill(~window_mask(q, k), -float("inf")).softmax(-1) @ v


def same_for_all(q, k, v):
    """The mask has one dimension: every query sees the same keys."""
    hide = torch.arange(k.shape[-2], device=k.device) > 5
    return scores_of(q, k).masked_fill(hide, -float("inf")).softmax(-1) @ v


def one_more_dimension(q, k, v):
    return hidden(q, k, v, lambda q, k: window_mask(q, k)[None, None, None])


def math_kernel(q, k, v, mask=None):
    """The kernel that this program asks for rounds less than the fast ones."""
    with sdpa_kernel(SDPBackend.MATH):
        return builtin(q, k, v) if mask is None else given(q, k, v, mask)


def nothing_in_a_token(q, k, v, mask=None):
    return (builtin(q, k, v) if mask is None else given(q, k, v, mask)).sum(-1)


def linear_for_each(x, w, scales):
    return torch.vmap(lambda scale: (x @ w) * scale)(scales)


def small_weights(draw, tokens):
    """One key has a much better score, and its value is 0. The rest have weights of 1.5e-8, which
    are 0 in 16 bits, and large values."""
    q, k, v = tensors([(1, 1, tokens, 16)] * 3, "zeros", draw)
    q[..., 0], k[..., 0, 0] = 9, 8
    v = v + 20000 + 20000 * torch.rand(v.shape, device=v.device, dtype=v.dtype)
    v[..., 0, :] = 0
    return [q, k, v]


def seen_and_hidden(kind, dtype, draw):
    """The same number of v is bad in two far tokens, so many queries see one of them and not both"""
    q, k, v = tensors(programs.qkv(600, 2, 32), "normal", draw, dtype)
    v[:, :, [0, 500], 0] = v[:, :, 300, 1] = float(kind)
    return [q, k, v]


def only_bad_keys(draw):
    q, k, v = tensors(programs.qkv(600, 2, 32), "normal", draw)
    k[:, :, 0] = -float("inf")
    return [q.abs() + 0.1, k, v]


def mask_changed(q, k, v, change):
    """The mask isn't what its first line says."""
    mask = window_mask(q, k, 100)
    change(mask)
    return hidden(q, k, v, lambda q, k: mask)


MASK_CHANGED = {
    "&=": lambda mask: operator.iand(mask, mask.roll(50, 0)),
    "by its method": lambda mask: mask.__iand__(mask.roll(50, 0)),
    "as out": lambda mask: torch.logical_and(mask, mask.roll(50, 0), out=mask),
    "as out, from others": lambda mask: torch.logical_and(
        ones(mask, mask).tril(), ones(mask, mask).triu(-20), out=mask
    ),
    "set_": lambda mask: mask.set_(mask & mask.roll(50, 0)),
    "filled": lambda mask: mask[:, 40:].masked_fill_(mask[:, :-40].roll(9, 0), False),
}
SIGMOIDS = [switched_off, filled_before, filled_after]
FORMULAS = [other_way, sigmoid_twice, sigmoid_of_minus, sigmoid_learned, sigmoid_flat]
FORMULAS += [sigmoid_changed, sigmoid_values_changed]
FORMULAS += [sigmoid_twisted, in_a_layer, reads_the_weights, reads_the_scores]
UNEVEN = [
    (3, 64, 64),
    (1, 64, 48),
    (2, 48, 80),
    (2, 61, 125),
    (1, 250, 101),
    (1, 16, 16),
]


def builtin_view(q, k, v):
    """Reads the answer as it lies in memory, which only works if it lies there as usual."""
    return builtin(q, k, v).view(q.shape[0], -1, v.shape[-1]) * 2


def builtin_swapped(q, k, v):
    return builtin(q, k, v).transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


def builtin_both(q, k, v):
    y = builtin(q, k, v)
    return y.transpose(1, 2).flatten(2), y.sum(-1)


def builtin_scaled(q, k, v, scale):
    return builtin(q, k, v, scale=scale)


def scaled_window(q, k, v, scale):
    return builtin(q, k, v, attn_mask=window_mask(q, k), scale=scale)


def builtin_autocast(q, k, v):
    with torch.autocast("cuda", torch.bfloat16):
        return builtin(q, k, v)


def builtin_swapped_twice(q, k, v):
    return builtin(q, k, v).transpose(1, 2).transpose(1, 2).view(len(q), -1, v.shape[-1])


def builtin_heads_apart(q, k, v):
    """The reshape does nothing, so what comes after it meets the heads as they lie in memory."""
    batch, heads, tokens, dim = q.shape
    y = builtin(q, k, v).transpose(1, 2).reshape(batch, tokens, heads, dim)
    return y.transpose(1, 2).view(batch, heads, -1)


def builtin_batch_flat(q, k, v):
    return builtin(q[:1], k[:1], v[:1]).transpose(1, 2).flatten(0, 1).transpose(0, 1).sum(-1)


def builtin_copy_changed(q, k, v):
    """`contiguous` makes a copy here, and a change to it doesn't reach the first one."""
    y = builtin(q, k, v).transpose(1, 2)
    y.contiguous().zero_()
    return y


def builtin_copied(q, k, v):
    return builtin(q, k, v).transpose(1, 2).contiguous().view(q.shape[0], q.shape[2], -1)


def builtin_settings(q, k, v):
    return builtin(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)


BUILT_IN = [builtin_view, builtin_swapped, builtin_both]
BUILT_IN += [builtin_autocast, builtin_swapped_twice, builtin_settings]
BUILT_IN += [builtin_heads_apart, builtin_batch_flat, builtin_copy_changed, builtin_copied]
BUILT_IN += [partial(builtin_scaled, scale=x) for x in (0.3, 0.0, -0.1)]


# ---- a matrix multiply, and what comes after it. The bias is a table with one row


def linear_gelu(x, w, b):
    return gelu(x @ w + b[0])


def linear_tanh_gelu(x, w, b):
    return gelu(x @ w + b[0], approximate="tanh")


def linear_relu(x, w, b):
    return relu(b[0] + torch.matmul(x, w))


def linear_bias(x, w, b):
    return x @ w + b[0]


def linear_only(x, w, b):
    return x @ w


def linear_layer(x, w, b):
    """As in torch.nn.Linear."""
    return gelu(torch_linear(x, w.t().contiguous(), b[0]))


def linear_every_second(x, w, b):
    """The weights aren't next to each other in memory."""
    return relu(x @ w[:, ::2] + b[0, ::2])


def linear_used_twice(x, w, b):
    y = x @ w
    return y + gelu(y + b[0])


def linear_changed(x, w, b):
    y = x @ w
    w.mul_(2)
    return gelu(y + b[0]) + w[0]


def linear_flat(x, w, b):
    return gelu(x[0] @ w + b[0])


def linear_layer_bias(x, w, b):
    return torch_linear(x, w.t().contiguous(), b[0])


LINEAR = [
    linear_flat,
    linear_layer_bias,
    linear_gelu,
    linear_tanh_gelu,
    linear_relu,
    linear_bias,
    linear_only,
    linear_layer,
]
LINEAR += [linear_every_second, linear_used_twice, linear_changed]


def linear_writes_x(x, w, b):
    y = x @ w
    relu(x, inplace=True)
    return gelu(y + b[0])


def linear_writes_by_place(x, w, b):
    y = x @ w
    silu(x, True)
    return relu(y + b[0])


def linear_out(x, w, b):
    y = x @ w
    torch.mul(w, 2, out=w)
    return gelu(y + b[0])


def linear_out_bias(x, w, b):
    y = x @ w
    b = b[0]
    torch.add(b, 3, out=b)
    return y + b


def linear_one_bias(x, w, b):
    return torch_linear(x, w.t().contiguous(), b[0, :1])


def linear_number_bias(x, w, b):
    return gelu(torch_linear(x, w.t().contiguous(), b[0, 0]))


def linear_bias_per_row(x, w, b):
    return torch_linear(x[0], w.t().contiguous(), x[1, :, :1] * b)


def linear_autocast(x, w, b):
    with torch.autocast("cuda", torch.bfloat16):
        return gelu(x @ w + b[0])


LINEAR += [linear_writes_x, linear_writes_by_place, linear_out, linear_out_bias, linear_one_bias]
LINEAR += [linear_number_bias, linear_bias_per_row, linear_autocast]


def linear_then(x, w, b, change):
    """Something is written into between the multiply and the bias."""
    y = x @ w
    change(x, w)
    return gelu(y + b[0])


WRITES = {
    "x += 1, by name": lambda x, w: x.__iadd__(1),
    "w *= 2, by name": lambda x, w: w.__imul__(2),
    "x, by its operator": lambda x, w: torch.ops.aten.mul_.Scalar(x, 2),
    "x, as the fifth argument": lambda x, w: normalize(x, 2.0, -1, 1e-12, x),
    "w, to keep rows short": lambda x, w: embedding(
        torch.arange(9, device=w.device), w, None, 0.01
    ),
    "x, two at once": lambda x, w: torch._foreach_mul_([x, w], 2),
    "x, in part": lambda x, w: x[:, 3:7].index_fill_(1, torch.zeros(1).long().to(x.device), 5),
}


def name_of(fn):
    return f"{fn.func.__name__} {fn.keywords}" if isinstance(fn, partial) else fn.__name__


def random_program(seed):
    """A kind of attention, sizes, numbers and a mask, all picked by the seed."""
    pick = random.Random(seed)
    names = list(MASKS) * 2 + list(LEFT_ALONE)
    batch, heads = pick.choice([1, 1, 2, 3]), pick.choice([1, 2, 4, 6])
    sizes = [16, 64, 128, 256, 320, 512, pick.randint(1, 700), pick.randint(1, 700)]
    queries, keys = pick.choice(sizes), pick.choice(sizes)
    if pick.random() < 0.6:
        keys = queries
    dim = pick.choice([16, 32, 48, 64, 128, pick.randint(1, 100)])
    wide = pick.choice([dim, dim, pick.choice([16, 64, 100])])  # numbers per value
    kind = pick.choice(["normal", "normal", *KINDS])
    dtype = pick.choice([torch.half, torch.half, torch.bfloat16, torch.float])
    plain = [programs.normal, programs.sigmoid, *FORMULAS]
    if pick.random() < 0.6:
        way, name = pick.choice([*WRITTEN, *SIGMOIDS[1:]]), pick.choice(names)
        fn, text = (
            partial(way, mask=(MASKS | LEFT_ALONE)[name]),
            f"{way.__name__}, {name}",
        )
    else:
        fn = pick.choice(plain)
        text = fn.__name__
        if fn in (in_a_layer, sigmoid_changed):  # they add values to queries or keys
            wide = dim
        if fn is in_a_layer:
            # With large numbers plain code gives NaN in nearly all rows, and rounding between the
            # two attentions moves the rest a lot, so there is nothing to compare with.
            kind = "normal" if kind in BIG else kind
    shapes = [
        (batch, heads, queries, dim),
        (batch, heads, keys, dim),
        (batch, heads, keys, wide),
    ]

    def make(draw):
        return tensors(shapes, kind, [seed, draw], dtype)

    text += f", queries {shapes[0]}, keys {shapes[1]}, values {wide}, {dtype}, {kind}"
    return text, fn, make, kind in BIG


def everything(suite, randoms=40, seed=0):
    """Yields (name, function, a function that makes its inputs, is rounding noisy)."""
    for name, (fn, shapes) in suite.items():
        for dtype in FLOATS:
            make = partial(make_inputs, shapes, "normal", dtype)
            yield f"{name}, {dtype}", fn, make, False
    for name, (fn, shapes) in programs.EDGES.items():
        for kind in KINDS:
            make = partial(make_inputs, shapes, kind, torch.half)
            yield f"{name}, {kind}", fn, make, kind in BIG
    for way in WRITTEN:
        for name, mask in (MASKS | LEFT_ALONE).items():
            shapes = programs.qkv(600, 2, 32)
            make = partial(make_inputs, shapes, "normal", torch.half)
            yield f"{way.__name__}, mask: {name}", partial(way, mask=mask), make, False
            make = partial(make_inputs, shapes, "infinity in k", torch.half)
            text = f"{way.__name__}, mask: {name}, infinity in k"
            yield text, partial(way, mask=mask), make, False
    for fn in (programs.causal, programs.sliding_window, programs.sliding_window_given):
        for kind in KINDS:
            make = partial(make_inputs, programs.qkv(600, 2, 32), kind, torch.float)
            yield f"{fn.__name__}, in 32 bits, {kind}", fn, make, kind in BIG
    for scale in (0.3, 0.0, -0.1):
        make = partial(make_inputs, programs.qkv(600, 2, 32), "normal", torch.half)
        yield f"masked, scale {scale}", partial(scaled_window, scale=scale), make, False
    for way in SIGMOIDS:
        for name, mask in (MASKS | LEFT_ALONE).items():
            for kind in KINDS:
                make = partial(make_inputs, programs.qkv(300, 2, 40), kind, torch.half)
                text = f"{way.__name__}, sigmoid, mask: {name}, {kind}"
                yield text, partial(way, mask=mask), make, kind in BIG
    for wide in (255, 256, 300):  # numbers per token
        for fn in (programs.sigmoid, programs.sigmoid_causal):
            make = partial(make_inputs, programs.qkv(200, 2, wide), "normal", torch.half)
            yield f"{fn.__name__}, {wide} numbers per token", fn, make, False
    for batch, queries, keys in UNEVEN:
        shapes = [(batch, 2, queries, 32)] + [(batch, 2, keys, 32)] * 2
        size = f"batch {batch}, {queries} queries, {keys} keys"
        for fn in (programs.normal, programs.sigmoid, *FORMULAS):
            make = partial(make_inputs, shapes, "normal", torch.half)
            yield f"{fn.__name__}, {size}", fn, make, False
    for fn in BUILT_IN:
        for queries, keys in ((197, 197), (100, 257), (17, 65), (600, 600)):
            for kind in KINDS:
                shapes = [(2, 3, queries, 40)] + [(2, 3, keys, 40)] * 2
                make = partial(make_inputs, shapes, kind, torch.half)
                yield (
                    f"{name_of(fn)}, {queries} x {keys}, {kind}",
                    fn,
                    make,
                    kind in BIG,
                )
    for fn in LINEAR:
        for rows, k, n in ((197, 100, 70), (40, 33, 64), (9, 768, 200)):
            for kind in KINDS:
                shapes = [(2, rows, k), (k, n), (1, n)]
                make = partial(
                    make_inputs,
                    shapes,
                    kind,
                    torch.bfloat16 if rows == 40 else torch.half,
                )
                yield (
                    f"{fn.__name__}, {2 * rows} x {k} x {n}, {kind}",
                    fn,
                    make,
                    kind in BIG,
                )
    for text, change in WRITES.items():
        make = partial(make_inputs, [(2, 197, 100), (100, 70), (1, 70)], "normal", torch.half)
        yield f"linear_then, {text}", partial(linear_then, change=change), make, False
    full = programs.qkv(600, 2, 32)
    for text, change in CHANGED.items():
        make = partial(make_inputs, full, "normal", torch.half)
        yield f"window_changed, {text}", partial(window_changed, change=change), make, False
    seen = MASKS | {"causal": causal_mask, "window": window_mask}
    for way in (hidden, given):
        for name, mask in seen.items():
            for kind, dtype in (("inf", torch.half), ("-inf", torch.float), ("nan", torch.half)):
                make = partial(seen_and_hidden, kind, dtype)
                text = f"{way.__name__}, mask: {name}, {kind} both seen and hidden, {dtype}"
                yield text, partial(way, mask=mask), make, False
        for dtype in FLOATS:
            for to in (torch.half, torch.bfloat16):
                for mask in (causal_mask, window_mask):
                    fn = partial(under_autocast, mask=mask, way=way, to=to)
                    make = partial(make_inputs, full, "normal", dtype)
                    text = f"{way.__name__}, {mask.__name__}, {dtype}, autocast to {to}"
                    yield text, fn, make, False
    for fn in (rounded_down, same_for_all, one_more_dimension):
        yield fn.__name__, fn, partial(make_inputs, full, "normal", torch.half), False
    for scale in (0.0, -0.1, 0.3):
        make = partial(make_inputs, full, "normal", torch.half)
        yield f"written out, scale {scale}", partial(times_scale, scale=scale), make, False
    yield "only bad keys to see", partial(hidden, mask=window_mask), only_bad_keys, False
    empty = [(1, 1, 300, 0)] * 3
    for mask, tokens in ((None, 16), (window_mask, 600), (causal_mask, 600)):
        name = mask.__name__ if mask else "no mask"
        make = partial(small_weights, tokens=tokens)
        yield f"math_kernel, {name}", partial(math_kernel, mask=mask), make, False
        make = partial(make_inputs, empty, "normal", torch.half)
        yield f"nothing_in_a_token, {name}", partial(nothing_in_a_token, mask=mask), make, False
    # More heads than CUDA starts side by side
    for fn in (partial(builtin_scaled, scale=None), programs.sigmoid):
        make = partial(make_inputs, [(8192, 8, 16, 16)] * 3, "normal", torch.half)
        yield f"{name_of(fn)}, 65536 heads", fn, make, False
    make = partial(make_inputs, [(17, 64), (64, 64), (4,)], "normal", torch.half)
    yield "linear_for_each", linear_for_each, make, False
    for text, change in MASK_CHANGED.items():
        make = partial(make_inputs, full, "normal", torch.half)
        yield f"mask_changed, {text}", partial(mask_changed, change=change), make, False
    for way in WRITTEN:
        make = partial(with_mask, full)
        yield (
            f"{way.__name__}, mask: an input",
            partial(from_outside, way=way),
            make,
            False,
        )
        make = partial(make_inputs, full, "normal", torch.half)
        yield (
            f"{way.__name__}, mask: per head",
            partial(way, mask=per_head),
            make,
            False,
        )
    for tokens in (129, 255, 256, 257, 512, 1000, 1025):  # around the blocks of 128
        for fn in (programs.sliding_window, programs.causal, unusual_scale):
            make = partial(make_inputs, programs.qkv(tokens, 2, 48), "normal", torch.half)
            yield f"{fn.__name__}, {tokens} tokens", fn, make, False
    for numbers in (4, 15, 16):  # per head. Some kernels don't take fewer than 16
        for fn in (
            programs.sliding_window,
            programs.sliding_window_given,
            programs.causal,
        ):
            make = partial(make_inputs, programs.qkv(600, 2, numbers), "normal", torch.half)
            yield f"{fn.__name__}, {numbers} numbers per head", fn, make, False
    make = partial(make_inputs, [(2, 6, 600, 32)] + [(2, 2, 600, 32)] * 2, "normal", torch.half)
    yield "a window, heads share keys", grouped_window, make, False
    shared = [(2, 6, 200, 32)] + [(2, 2, 200, 32)] * 2
    make = partial(make_inputs, shared, "normal", torch.half)
    yield "sigmoid_shared, heads share keys", sigmoid_shared, make, False
    make = partial(make_inputs, programs.qkv(512, 2, 32), "normal", torch.half)
    yield "a mask by chance", partial(hidden, mask=by_chance), make, False
    for i in range(seed, seed + randoms):
        text, *rest = random_program(i)
        yield f"random program {i} ({text})", *rest


def with_mask(shapes, draw):
    args = tensors(shapes, seed=draw)
    return [*args, window_mask(*args[:2], 100)]


def make_inputs(shapes, kind, dtype, draw):
    return tensors(shapes, kind, draw, dtype)


def suite_of(held_out=False):
    if held_out:
        return importlib.import_module("held_out").HELD_OUT
    full = {f"{name} (full size)": x for name, x in programs.ALL_FAMILIES.items()}
    return programs.SMALL | programs.PRACTICE | full


def run_from(folder, held_out, randoms, seed, part, of):
    passes = compiler.saved(folder) if folder else compiler.saved()
    checks = everything(suite_of(held_out), randoms, seed)
    yield from one_part(checks, lambda fn, make, noisy: compare(fn, make, passes, noisy), part, of)
    for (
        name,
        times,
    ) in used.items():  # a pass that never does anything is never wrong either
        print(f"USED   {name} in {times} checks")


in_parallel = partial(parts.in_parallel, __file__)


if __name__ == "__main__":
    command_line(__doc__, run_from, "NVIDIA with PyTorch")
