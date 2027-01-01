"""Let neighbouring lanes handle neighbouring numbers, then read whole blocks at once.

An Intel GPU runs 16 lanes together. By default each lane asks memory for its own few bytes, from
places far apart. If lane 0 handles number 0, lane 1 number 1 and so on, one request can fetch up
to 256 bytes for all 16.
"""

from collections import defaultdict

from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UOp, UPat

CHIPS = ["CL"]
LANES = 16


def terms(index):
    return list(index.get_idx().simplify().split_uop(Ops.ADD))


def even(u):
    """Is this part of an address always a multiple of 2?"""
    if u.op is Ops.WHERE:
        return even(u.src[1]) and even(u.src[2])
    return u.divides(2) is not None


def code(sink, chip):
    lanes = [r for r in sink.toposort() if r.op is Ops.RANGE and r.arg == (AxisType.LOCAL, 0)]
    if not lanes or lanes[0].vmax + 1 != LANES:
        return None
    lane, groups = lanes[0], defaultdict(dict)
    for u in sink.toposort():
        if u.op is not Ops.LOAD or u.src[0].op is not Ops.INDEX or u.dtype not in NAMES:
            continue
        buffer, index = u.src[0].src
        parts = terms(index)
        offset = sum(p.val for p in parts if p.op is Ops.CONST)
        base = [p for p in parts if p.op is not Ops.CONST and p is not lane]
        in_order = lane in parts and not any(lane in p.ranges for p in base)
        always = index.get_valid().op is Ops.CONST
        aligned = all(map(even, base)) and offset % 2 == 0
        if buffer.addrspace is AddrSpace.GLOBAL and in_order and aligned and always:
            first = UOp.usum(*base) if base else index.const_like(0)
            groups[buffer, first, offset % LANES][offset // LANES] = u
    new = {}
    for (buffer, base, start), members in groups.items():
        waiting = sorted(members)
        while waiting:
            run = next(
                n for n in (8, 4, 2, 1) if waiting[:n] == list(range(waiting[0], waiting[0] + n))
            )
            at = base + (waiting[0] * LANES + start)
            if run == 1:
                new[members[waiting[0]]] = buffer.index(at).load(arg="block")
            else:
                block = UOp(Ops.SHRINK, src=(buffer, at, UOp.const(run))).load(arg="block")
                new.update({members[waiting[0] + i]: block.index(i) for i in range(run)})
            waiting = waiting[run:]
    return sink.substitute(new, name="intel block reads")


NAMES = {dtypes.half: ("half", "ushort", "_us"), dtypes.float: ("float", "uint", "")}


def render(chip):
    if chip.__name__ != "OpenCLRenderer":
        return None

    def block(ctx, x, place):
        name, raw, suffix = NAMES[x.dtype]
        n = x.max_numel() if x.max_numel() > 1 else ""
        read = f"intel_sub_group_block_read{suffix}{n}"
        return f"as_{name}{n}({read}((const __global {raw}*){ctx[place]}))"

    def header(text):
        """Make sure exactly 16 lanes run together, if the code counts on it."""
        if "sub_group" not in text or "intel_reqd_sub_group_size" in text:
            return text
        lanes = f"__attribute__((intel_reqd_sub_group_size({LANES}))) "
        return text.replace("__kernel void", lanes + "__kernel void", 1)

    return PatternMatcher(
        [(UPat(Ops.LOAD, arg="block", src=(UPat.var("place"),), name="x"), block)]
    ), header
