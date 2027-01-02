"""Hand whole attentions to cuDNN, NVIDIA's library, which computes them in one kernel.

XLA runs softmax(q @ k * scale) @ v as three kernels, and writes all scores to memory in between.
cuDNN's kernel (flash attention) works on small tiles and keeps their scores on the chip. It also
skips tiles that a causal mask or a sliding window hides. Other fixed masks are added to the scores.

Infinities, NaNs and huge scores can come out differently there. So the program looks at the largest
numbers first, and runs the old steps if they are too large.
"""

import json
from functools import reduce
from pathlib import Path

import numpy as np
from jax._src.cudnn import fused_attention_stablehlo as cudnn
from jax._src.interpreters.mlir import make_ir_context
from jax.extend.mlir import ir

from xla.compiler import load

CHIPS = ["CUDA"]
# Scores per head. Below that, looking at the numbers costs more than it saves
LEAST = 128 * 128
HIDE = {"f16": -(2.0**15), "bf16": -(2.0**41)}  # what JAX adds to hidden scores for cuDNN
masks = load(Path(__file__).with_name("only_visible.py"))


def graph(program):
    for step in list(program.steps.values()):
        if step.op == "dot" and step.dtype in HIDE and (found := attention(program, step)):
            replace(program, *forward(program, step, found[0]), *found[1:])


def replace(program, old, names, q, k, v, scale, mask, fill):
    t, batch = old.dtype, [x for x in names if x and x[0] == "batch"]
    given = list(dict.fromkeys(x for x, _ in (q, k, v)))
    if mask and any(x.op == "parameter" and x not in given for x in before(mask[0], given)):
        return  # the mask is an input too, and the steps below only hand on q, k and v
    q, k, v = (flat(program, *x, [*batch, *last]) for x, last in ((q, "QH"), (k, "KH"), (v, "KD")))
    (_, heads, tokens, size), (_, _, keys, wide) = q.shape, v.shape
    if tokens * keys < LEAST or any(n % 8 or n > 256 for n in (size, wide)):
        return
    still_needed = before(program.root, [old])
    if any(
        x in still_needed
        for x in before(old, given)
        if x.op in ("dot", "exponential") and x is not old
    ):
        return  # somebody else reads the scores or weights
    # The scores are at most this large, so that hidden ones are sure to get a weight of 0
    kind, window, inputs, limit = (
        cudnn.MaskType.NO_MASK,
        0,
        [q, k, v],
        min(1e30, -fill - 200),
    )
    fine = []
    if mask:
        mask, sees = mask_of(program, *mask, batch), masks.work_out(mask[0])
        if sees is None:
            given.append(mask)
            seen = program.reduce(
                "or",
                program.add("reshape", "pred", (mask.shape[1] * tokens, keys), mask),
                "false",
                1,
            )
            fine.append(
                program.reduce("and", seen, "true", 0)
            )  # a token that sees nothing gets NaN
        else:
            sees = masks.work_out(mask)[0]
            if not sees.any(-1).all():
                return
            window = int(sees[0, -1].sum())
        if sees is not None and tokens == keys and (sees == band(tokens, window)).all():
            kind, window = cudnn.MaskType.CAUSAL, window if window < keys else 0
        else:
            window, limit = 0, min(limit, -HIDE[t] / 2 - 200)
            add = [program.number(x, t, mask.shape) for x in (0, HIDE[t])]
            inputs.append(program.add("select", t, mask.shape, mask, *add))
    with make_ir_context():
        kinds = {"f16": ir.F16Type, "bf16": ir.BF16Type}
        config = cudnn.create_dot_product_attention_backend_config(
            1, heads, tokens, keys, kinds[t].get(), scale, 0, 0.0, kind,
            cudnn.AttentionLayout.BNTH.value, window, 1, False, False,
        )  # fmt: skip
    name = cudnn.get_custom_call_name(len(inputs) > 3, False, False)
    rest = f'custom_call_target="{name}", api_version=API_VERSION_STATUS_RETURNING, '
    # the order in memory that cuDNN needs. Without the space, Program drops it
    row_by_row = " {3,2,1,0}"
    rest += f"operand_layout_constraints={{{', '.join(x.type + row_by_row for x in inputs)}}}, "
    shape = (1, heads, tokens, wide)
    new = program.add(
        "custom-call",
        t,
        shape,
        *inputs,
        rest=rest + f"backend_config={json.dumps(config)}",
    )
    new.type = f"({new.type}{row_by_row}, u8[0] {{0}})"
    new = program.add("get-tuple-element", t, shape, new, rest="index=0")
    new = unflat(program, new, old, names, [*batch, "Q", "D"])

    top = [largest(program, x) for x in (q, k, v)]
    bound = program.add("multiply", "f32", (), top[0], top[1])
    bound = program.add("multiply", "f32", (), bound, program.number(abs(scale) * size, "f32"))
    fine += [program.add("compare", "pred", (), x, program.number(y, "f32"), rest="direction=LT")
             for x, y in ((bound, limit), (top[2], "inf"))]  # fmt: skip
    fine = reduce(lambda a, b: program.add("and", "pred", (), a, b), fine)
    parts = [function(program, f"{new.name}.{i}", given, x) for i, x in enumerate((new, old))]
    every = program.add("tuple", t, (), *given)
    every.type = f"({', '.join(x.type for x in given)})"
    rest = f"true_computation=%{parts[0]}, false_computation=%{parts[1]}"
    program.replace(old, program.add("conditional", t, old.shape, fine, every, every, rest=rest))


def mask_of(program, mask, names, batch):
    """The mask as (1, heads, tokens, keys), or with one head if all of them share it."""
    step, short = back(mask, names)
    if step.op == "broadcast":
        short = [short[i] for i in step.dims("dimensions")]
        if sorted(filter(None, short), key=str) == ["K", "Q"]:
            return flat(program, step.args[0], short, "QK")
    return flat(program, mask, names, [*batch, "Q", "K"])


def band(tokens, window):
    """Each token sees itself and the ones before it, this many in all."""
    return np.tri(tokens, dtype=bool) & ~np.tri(tokens, k=-window, dtype=bool)


def largest(program, x):
    x = program.add("abs", x.dtype, x.shape, x)
    x = program.add("reshape", x.dtype, (int(np.prod(x.shape)),), x)
    return program.add("convert", "f32", (), program.reduce("maximum", x, "-inf", 0))


def before(step, given, found=None):
    """The step and all that it needs, in order, up to what is given."""
    found = {} if found is None else found
    if step not in found:
        for x in [] if step in given else step.args:
            before(x, given, found)
        found[step] = True
    return found


def function(program, name, given, root):
    """Write the steps from what is given up to the root as a function of their own."""
    types = ", ".join(x.type for x in given)
    lines = [f"  %given = ({types}) parameter(0)"]
    for step in before(root, given):
        if step.op == "parameter" and step not in given:
            raise ValueError(f"{name} needs the input {step.name}")  # XLA would stop the process
        inside = ", ".join(f"%{x.name}" for x in step.args) or step.inside
        code = f"{step.op}({inside}){step.rest}"
        if step in given:
            code = f"get-tuple-element(%given), index={given.index(step)}"
        lines.append(f"  {'ROOT ' if step is root else ''}%{step.name} = {step.type} {code}")
    program.others += (
        f"%{name} (given: ({types})) -> {root.type} {{\n" + "\n".join(lines) + "\n}\n\n"
    )
    return name


# ---- recognising it. Every dimension gets a name: ("batch", i), Q, K, H or D. Size 1 gets None.


def attention(program, step):
    """(names of its dimensions, q, k, v, scale, mask or None, what hides scores), or None"""
    n = len(step.dims("lhs_batch_dims"))
    names = [("batch", i) for i in range(n)]
    left = len(step.args[0].shape) - n - 1
    for turned in (False, True):
        ends = ["D"] * left + ["Q"] * (len(step.shape) - n - left) if turned else (
            ["Q"] * left + ["D"] * (len(step.shape) - n - left))  # fmt: skip
        out = [x if size > 1 else None for x, size in zip(names + ends, step.shape, strict=True)]
        sides = split(step, out, "K")
        if sides is None or out.count("Q") != 1 or out.count("D") != 1:
            return None
        weights, v = sides[::-1] if turned else sides
        if found := softmax(program, *back(*weights)):
            (q, k, scale, mask, fill), v = found, back(*v, step.dtype)
            batch = {x for x in out if x and x[0] == "batch"}
            right = all(
                x.dtype == step.dtype and set(filter(None, have)) == batch | set(want)
                for (x, have), want in ((q, "QH"), (k, "KH"), (v, "KD"))
            )  # fmt: skip
            return (out, q, k, v, scale, mask, fill) if right else None
    return None


def softmax(program, step, names):
    if step.op != "divide" or "K" not in names:
        return None
    axis, power = names.index("K"), step.args[0]
    total = per_row(program, step.args[1], axis, "add", 0)
    if power.op != "exponential" or total is None or masks.through(total, "convert") is not power:
        return None
    x = power.args[0]
    if x.op != "subtract" or per_row(program, x.args[1], axis, "maximum", -np.inf) is not x.args[0]:
        return None  # without taking the largest off first, large scores give NaN. cuDNN's don't
    x = x.args[0]
    x, names = back(x, names)
    mask, fill = None, -np.inf
    if x.op == "select":
        keep, x, other = x.args
        if masks.constant(x) is not None:
            keep, x, other = program.add("not", "pred", keep.shape, keep), other, x
        mask, fill = (keep, names), masks.constant(other)
        if fill is None or fill > -1000:
            return None
    elif x.op == "add" and (added := masks.work_out(x.args[1])) is not None:
        if not np.isin(added, (0, -np.inf)).all():
            return None
        zero = program.number(0, x.dtype, x.shape)
        mask = (
            program.add("compare", "pred", x.shape, x.args[1], zero, rest="direction=EQ"),
            names,
        )
        x = x.args[0]
    x, names = back(x, names)
    scale = 1.0
    while x.op in ("multiply", "divide") and (by := masks.constant(x.args[1])):
        scale = scale * by if x.op == "multiply" else scale / by
        x, names = back(x.args[0], names)
    if x.op != "dot" or (sides := split(x, names, "H")) is None:
        return None
    q, k = sides if "Q" in sides[0][1] else sides[::-1]
    return back(*q, step.dtype), back(*k, step.dtype), scale, mask, fill


def split(dot, names, summed):
    """Names for the dimensions of both inputs of a matrix multiply, from those of its answer."""
    left, right = ([None] * len(x.shape) for x in dot.args)
    over = dot.dims("lhs_contracting_dims"), dot.dims("rhs_contracting_dims")
    if len(over[0]) != 1:
        return None
    size = dot.args[0].shape[over[0][0]]
    left[over[0][0]] = right[over[1][0]] = summed if size > 1 else None
    names = list(names)
    for a, b in zip(dot.dims("lhs_batch_dims"), dot.dims("rhs_batch_dims"), strict=True):
        left[a] = right[b] = names.pop(0)
    for side, taken in ((left, "lhs"), (right, "rhs")):
        used = dot.dims(f"{taken}_batch_dims") + dot.dims(f"{taken}_contracting_dims")
        for i in range(len(side)):
            if i not in used:
                side[i] = names.pop(0)
    return (dot.args[0], left), (dot.args[1], right)


def back(step, names, dtype=None):
    """Go back through steps that only move numbers, or change their type (not away from dtype)."""
    while step.op in ("transpose", "reshape", "convert"):
        before = step.args[0]
        if step.op == "transpose":
            dims = step.dims("dimensions")
            names = [names[dims.index(i)] for i in range(len(dims))]
        elif step.op == "reshape":
            if [n for n in step.shape if n > 1] != [n for n in before.shape if n > 1]:
                break
            rest = [x for x, n in zip(names, step.shape, strict=True) if n > 1]
            names = [rest.pop(0) if n > 1 else None for n in before.shape]
        elif before.dtype not in ("f16", "bf16", "f32") or dtype and before.dtype != dtype:
            break
        step = before
    return step, names


def forward(program, step, names):
    """The other way: on through steps that only move the answer, so cuDNN writes it in place."""
    while len(users := program.users(step)) == 1 and users[0].op in (
        "transpose",
        "reshape",
    ):
        after = users[0]
        if after.op == "transpose":
            names = [names[i] for i in after.dims("dimensions")]
        elif [n for n in step.shape if n > 1] != [n for n in after.shape if n > 1]:
            break
        else:
            rest = [x for x in names if x]
            names = [rest.pop(0) if n > 1 else None for n in after.shape]
        step = after
    return step, names


def per_row(program, step, axis, how, start):
    """What is summed up (or its largest taken) over the axis, if that is then repeated along it."""
    others = tuple(i for i in range(len(step.shape)) if i != axis)
    if step.op != "broadcast" or step.dims("dimensions") != others:
        return None
    step = masks.through(step, "broadcast", "convert", "reshape")
    if step.op != "reduce" or len(step.args) != 2 or step.dims("dimensions") != (axis,):
        return None
    right = masks.constant(step.args[1]) == start and program.function(step) == how
    return step.args[0] if right else None


def flat(program, x, names, order):
    """Turn it into (1, batch and heads, tokens, numbers), which is what cuDNN wants."""
    names = [n for n in names if n]
    sizes = [n for n in x.shape if n > 1]
    x = program.add("reshape", x.dtype, sizes, x)
    turn = [names.index(n) for n in order]
    sizes = [sizes[i] for i in turn]
    x = program.add(
        "transpose",
        x.dtype,
        sizes,
        x,
        rest=f"dimensions={{{','.join(map(str, turn))}}}",
    )
    return program.add("reshape", x.dtype, (1, int(np.prod(sizes[:-2])), *sizes[-2:]), x)


def unflat(program, x, old, names, order):
    """The other way around, into the shape of the old answer."""
    names = [n for n in names if n]
    sizes = dict(zip(names, [n for n in old.shape if n > 1], strict=True))
    x = program.add("reshape", x.dtype, [sizes[n] for n in order], x)
    turn = ",".join(str(order.index(n)) for n in names)
    x = program.add(
        "transpose",
        x.dtype,
        [sizes[n] for n in names],
        x,
        rest=f"dimensions={{{turn}}}",
    )
    return program.add("reshape", x.dtype, old.shape, x)
