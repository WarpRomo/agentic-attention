"""Widen numbers before multiplying, so multiply and add become one instruction.

For 16-bit inputs tinygrad multiplies in 16 bits, converts the product to 32 bits, then adds it.
Converting the two inputs first lets the chip do the multiply and the add in a single step. It also
rounds less, so answers get slightly closer to exact.
"""

from tinygrad.dtype import dtypes
from tinygrad.uop.ops import PatternMatcher, UPat, graph_rewrite

CHIPS = ["CL"]

rules = PatternMatcher(
    [
        (
            UPat.var("a", dtype=dtypes.half)
            .__mul__(UPat.var("b", dtype=dtypes.half))
            .cast(dtypes.float),
            lambda a, b: a.cast(dtypes.float) * b.cast(dtypes.float),
        ),
    ]
)


def code(sink, chip):
    return graph_rewrite(sink, rules, name="fused multiply add")
