"""Undo divisions by a length that is only known when the program runs.

A language model looks back at a memory that grows with every token, so its length is a variable.
When heads share keys, tinygrad merges loops into one position, like head * length + key, and takes
it apart again with position // length and position % length. It can cancel those for fixed lengths,
but misses it when the length is a sum such as start + 128. Then every number read costs divisions,
and no other pass can see which loop reads what. Here head * length + key becomes head and key again.
"""

from tinygrad.codegen.simplify import pm_flatten_range
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import symbolic

CHIPS = ["CL", "CUDA"]


def how_often(term, length):
    """n if term is n * length. The length may be multiplied out: 256 * start + 32768."""
    factors = list(term.split_uop(Ops.MUL))
    for i, f in enumerate(factors):
        times, left = divmod(f.const_factor(), length.const_factor())
        if f.op is Ops.CONST or left or times < 1:
            continue
        one = f.divides(times)
        if one is not None and one.simplify() is length.simplify():
            return UOp.const(times).uprod(*factors[:i], *factors[i + 1 :])
    return None


def cancel(d, x, length):
    if length.op is Ops.CONST or length.vmin <= 0:
        return None
    whole, rest = [], []
    for term in x.split_uop(Ops.ADD):
        n = how_often(term, length)
        (rest if n is None else whole).append(term if n is None else n)
    if not whole:
        return None
    rest = UOp.const(0).usum(*rest)  # Ops.DIV rounds down, so this is right for any rest
    return rest % length if d.op is Ops.MOD else (rest // length).usum(*whole)


divisions = UPat((Ops.DIV, Ops.MOD), dtypes.weakint, src=(UPat.var("x"), UPat.var("length")), name="d")
rules = PatternMatcher([(divisions, cancel)])


def early(ast, chip):
    found = [u for u in ast.backward_slice if u.op in (Ops.DIV, Ops.MOD)]
    if not any(u.dtype is dtypes.weakint and cancel(u, *u.src) is not None for u in found):
        return None
    return graph_rewrite(ast, rules + symbolic + pm_flatten_range, name="cancel lengths")
