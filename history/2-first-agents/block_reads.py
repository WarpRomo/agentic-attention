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


def reads(ast):
    return [u for u in ast.backward_slice if u.op is Ops.INDEX and u.addrspace is AddrSpace.GLOBAL]


def plan(k):
    outputs = [r for r in k.rngs if r not in k.reduce_ranges and r.vmax + 1 >= LANES]
    outputs = [r for r in outputs if (r.vmax + 1) % LANES == 0]
    # The axis along which the reads inside the loop walk through memory in order.
    busy = [u for u in reads(k.ast) if any(r in u.src[1].ranges for r in k.reduce_ranges)]
    in_order = {r: sum(r in terms(u.src[1]) for u in busy) for r in outputs}
    axis = max(outputs, key=in_order.get, default=None)
    if axis is None or in_order[axis] == 0:
        return False
    lane = UOp.range(LANES, -1, AxisType.WARP)
    rest, _ = k.shift_to(axis, LANES, AxisType.LOCAL, input_new_rng=lane)
    # Work on 4 rows together, so what one of them reads is used 4 times.
    others = [r for r in k.rngs if r.axis_type is AxisType.GLOBAL and r is not rest]
    shared = [r for r in others if any(r not in u.src[1].ranges for u in reads(k.ast))]
    if shared and k.reduceop is not None:
        unroll(k, shared[-1], 4)
    unroll(k, rest, 4)
    for r in [r for r in k.rngs if r in k.reduce_ranges][-1:]:
        unroll(k, r, 4)
    return True


def unroll(k, axis, most):
    for size in (8, 4, 2):
        if size <= most and axis.src[0].divides(size) is not None:
            return k.shift_to(axis, size, AxisType.UPCAST)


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
        aligned = all(p.divides(2) is not None for p in base) and offset % 2 == 0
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
        if "intel_sub_group" not in text:
            return text
        lanes = f"__attribute__((intel_reqd_sub_group_size({LANES}))) "
        return text.replace("__kernel void", lanes + "__kernel void", 1)

    return PatternMatcher(
        [(UPat(Ops.LOAD, arg="block", src=(UPat.var("place"),), name="x"), block)]
    ), header
