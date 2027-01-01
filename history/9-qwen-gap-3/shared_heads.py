"""Take apart a loop that tinygrad merged, so shared keys can use the matrix units.

When several query heads share a key head, tinygrad merges "head" and "token" into one loop r. The
keys are then read at r // 512, so both inputs move with r, no loop belongs to the queries alone,
and tinygrad can't use the matrix units. Written as r = 512 * a + b, the keys only need a.

A GPU counts teams in 3 directions, so tinygrad multiplies the last loops if there are more. If one
of those has a length that's only known when the program runs, like the keys remembered so far, some
chips can't launch the kernel. The extra loop can cause that, so then such a loop goes first.
"""

from tinygrad.codegen.simplify import pm_flatten_range
from tinygrad.uop.ops import Ops, graph_rewrite
from tinygrad.uop.symbolic import symbolic

CHIPS = ["CL", "CUDA"]


def early(ast, chip):
    if not any(u.op is Ops.REDUCE for u in ast.backward_slice):
        return None
    ranges = [u for u in ast.backward_slice if u.op is Ops.RANGE]
    fresh = max((r.axis_id[0] for r in ranges), default=0) + 1
    cuts = {}
    for u in ast.backward_slice:
        if u.op is Ops.DIV and u.src[0] in ranges and u.src[1].op is Ops.CONST:
            cuts.setdefault(u.src[0], set()).add(u.src[1].val)
    new = {}
    for r, sizes in cuts.items():
        size = min(sizes)
        if len(sizes) == 1 and r.src[0].divides(size) is not None and r.vmax + 1 > size > 1:
            outer = r.replace(src=(r.src[0].divides(size),))
            inner = r.replace(src=(r.src[0].const_like(size),), arg=(r.axis_type, fresh))
            new[r], fresh = outer * size + inner, fresh + 1
    if not new:
        return None
    ast = ast.substitute(new, extra_pm=pm_flatten_range)
    ast = graph_rewrite(ast, symbolic + pm_flatten_range, name="unmerge loops")
    # (start + 3) * 4 becomes one multiply-and-add, and the code that launches kernels has none.
    return varying_first(ast) if Ops.MULACC in chip.code_for_op else ast


def varying_first(ast):
    """If there are more than 3 loops over teams, swap those of variable length to the front."""
    loops = {r for end in ast.src if end.op is Ops.END for r in end.src[1:]}
    loops = sorted((r for r in loops if r.vmax > 0), key=lambda r: r.arg)
    if len(loops) <= 3:
        return ast
    order = list(loops)
    for i, r in enumerate(r for r in loops if r.src[0].op is not Ops.CONST):
        j = order.index(r)
        order[i], order[j] = order[j], order[i]
    new = {r: r.replace(arg=(r.axis_type, *place.axis_id)) for r, place in zip(order, loops)}
    return ast.substitute(new, walk=True)
