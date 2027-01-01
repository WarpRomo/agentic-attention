"""Time attention with and without our passes, and check that the answers are still right.

DEV=CL python measure.py
"""

import argparse
import contextlib
import gc
import importlib
import io
import json
import time
from pathlib import Path

import numpy as np
from tinygrad import Device, TinyJit, dtypes
from tinygrad.codegen.compile import compile_linear
from tinygrad.engine.realize import link_linear, run_linear
from tinygrad.helpers import Context, GlobalCounters
from tinygrad.uop.ops import Ops, UOp

import compiler
import programs


def run(jitted, args):
    """GPU time in ms, summed over the kernels it takes."""
    GlobalCounters.reset()
    with Context(DEBUG=2), contextlib.redirect_stdout(io.StringIO()):
        jitted(*args)
        Device[Device.DEFAULT].synchronize()
    return GlobalCounters.time_sum_s * 1000


def answer(fn, args):
    if getattr(getattr(fn, "func", fn), "writes", False):
        args = [a.clone().realize() for a in args]  # else one run's writes hide the next one's bugs
    out = fn(*args)
    parts = out if isinstance(out, tuple) else (out,)
    parts[0].realize(*parts[1:])
    return np.concatenate([from_chip(p).astype("f4") for p in parts])


def from_chip(x, most=2**22):
    """All numbers of x in one row. Intel's driver crashes if about 32 MB are copied at once."""
    row = x.reshape(-1)
    if row.shape[0] <= most:
        return row.numpy()
    pieces = [row[i : i + most] for i in range(0, row.shape[0], most)]
    return np.concatenate([p.contiguous().realize().numpy() for p in pieces])


def check(fn, shapes, passes, dtype=dtypes.half):
    """Compare our answer and plain tinygrad's with the exact one, worked out in 32 bits."""
    args = programs.inputs(shapes, dtype)
    exact, plain = answer(fn, [a.cast(dtypes.float) for a in args]), answer(fn, args)
    with compiler.use(passes):
        ours = answer(fn, args)
    error_plain, error_ours = (float(np.abs(x - exact).max()) for x in (plain, ours))
    # Allow a little extra rounding next to plain tinygrad in the same precision. NaN fails.
    right = error_ours <= 1.5 * error_plain + 1e-3 * float(np.abs(exact).max())
    return {"right": bool(right), "error_ours": error_ours, "error_plain": error_plain}


def timed_twice(jitted, args):
    return run(jitted, args), run(jitted, args)


def measure(fn, shapes, versions, warm_up=1.5, rounds=12, copies=3):
    """Time each version (a list of passes). Returns {name: ms} and {name: speedup over the first}.

    Three things make identical code run at different speeds here. A laptop GPU keeps changing its
    clocks, so versions take turns, run by run, and we compare runs right next to each other. And
    now and then a big buffer lands somewhere in memory that is twice as fast, for as long as it
    lives. So every version is compiled 3 times, with its own memory, and the middle one counts.
    Last, what ran just before matters, so each version runs once untimed before it is timed, and
    the order is new in every round.
    """
    gc.collect()  # let go of the last program's memory: a full GPU gets 10 times slower
    Device[Device.DEFAULT].allocator.free_cache()
    args, jitted = programs.inputs(shapes), {}
    for copy in range(copies):
        for name, passes in versions.items():
            jitted[name, copy] = TinyJit(fn)  # it works out everything fn returns
            with compiler.use(passes):
                for _ in range(3):  # tinygrad compiles for good on the second run
                    jitted[name, copy](*args)
    warm = time.time() + warm_up
    while time.time() < warm:
        run(jitted[name, copy], args)
    times, every = np.zeros((rounds, len(jitted))), list(jitted.values())
    for turn in times:
        for i in np.random.permutation(len(every)):
            turn[i] = timed_twice(every[i], args)[1]
    times = times.reshape(rounds, copies, len(versions))
    ms = np.median(np.median(times, axis=0), axis=0)
    speedup = np.median(np.median(times[..., :1] / times, axis=0), axis=0)
    return tuple(dict(zip(versions, x.tolist(), strict=True)) for x in (ms, speedup))


def is_gpu_code(text):
    return "__kernel void" in text or ".entry" in text


def steps(fn, shapes, passes, launches=40, together=False):
    """Each kernel of a program, in order: its name, time, code, and which passes changed it.

    tinygrad's own times for single kernels are off on both chips here, so each one is launched
    many times in a row and timed from outside. With together=True, kernels with the same code are
    timed once and counted, because a big model repeats the same few in every layer.
    """
    args, found = programs.inputs(shapes), {}
    device = Device[Device.DEFAULT]
    with compiler.use(passes):
        out = fn(*args)
        parts = out if isinstance(out, tuple) else (out,)
        program, outside = parts[0].linear_with_externs(*parts[1:])
        calls = [compile_linear(UOp(Ops.LINEAR, src=(call,))) for call in program.src]

    # A linked kernel holds on to GPU memory, and a full GPU is many times slower. So one at a time.
    def linked(call):
        return link_linear(call, list(outside))

    for call in calls:
        run_linear(linked(call), input_uops=outside)
    for i, call in enumerate(calls):
        # tinygrad wraps the kernel in small programs that launch it. Pick out the kernel itself.
        name, code, lanes = "copy", "", []
        for u in call.toposort(enter_calls=True):
            if u.op is Ops.PROGRAM and len(u.src) > 2 and is_gpu_code(u.src[2].arg):
                name, code = u.src[0].arg.function_name, u.src[2].arg
                special = [x for x in u.src[0].toposort() if x.op is Ops.SPECIAL]
                lanes = sorted((str(x.arg), str(x.vmax + 1)) for x in special)
        key = (name, code, str(lanes)) if together else i
        if key in found:
            found[key]["count"] += 1
            continue
        step, times = linked(call), []
        for _ in range(5):
            device.synchronize()
            begin = time.perf_counter()
            for _ in range(launches):
                run_linear(step, input_uops=outside)
            device.synchronize()
            times.append((time.perf_counter() - begin) / launches * 1000)
        by = compiler.fired.get(name, [])
        found[key] = dict(name=name, ms=min(times), passes=by, code=code, lanes=lanes, count=1)
    if not together:
        return [{k: v for k, v in s.items() if k != "count"} for s in found.values()]
    return [s | dict(ms=s["ms"] * s["count"]) for s in found.values()]


def same_code(fn, shapes, first, second):
    """Do two lists of passes compile a program to exactly the same kernels?"""
    kernels = [
        [(s["name"], s["code"], s["lanes"]) for s in steps(fn, shapes, passes, launches=1)]
        for passes in (first, second)
    ]
    return kernels[0] == kernels[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", nargs="*", help="names in passes/. Default: all of them")
    parser.add_argument("--held-out", action="store_true", help="the programs agents never get")
    parser.add_argument("--only", nargs="*", help="names of programs")
    parser.add_argument("--json", type=Path)
    a = parser.parse_args()
    passes = compiler.saved()
    if a.passes is not None:
        passes = [p for p in passes if p.__name__ in a.passes]
    suite = importlib.import_module("held_out").HELD_OUT if a.held_out else programs.PRACTICE
    results = {}
    print(f"{Device.DEFAULT:26}{'plain ms':>9}{'ours ms':>9}  speedup")
    for name, (fn, shapes) in suite.items():
        if a.only and name not in a.only:
            continue
        ms, faster = measure(fn, shapes, {"plain": [], "ours": passes})
        r = results[name] = {**ms, "speedup": faster["ours"], **check(fn, shapes, passes)}
        note = (
            ""
            if r["right"]
            else f"  WRONG: off by {r['error_ours']:.2g}, plain {r['error_plain']:.2g}"
        )
        print(
            f"{name:26}{r['plain']:9.2f}{r['ours']:9.2f}  {r['speedup']:.2f}x{note}",
            flush=True,
        )
    if a.json:
        a.json.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
