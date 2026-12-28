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
from tinygrad.helpers import Context, GlobalCounters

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
    out = fn(*args)
    parts = out if isinstance(out, tuple) else (out,)
    parts[0].realize(*parts[1:])
    return np.concatenate([p.numpy().astype("f4").ravel() for p in parts])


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


def measure(fn, shapes, versions, warm_up=1.5, rounds=12, copies=3):
    """Time each version (a list of passes). Returns {name: ms} and {name: speedup over the first}.

    Two things make identical code run at different speeds here. A laptop GPU keeps changing its
    clocks, so versions take turns, run by run, and we compare runs right next to each other. And
    now and then a big buffer lands somewhere in memory that is twice as fast, for as long as it
    lives. So every version is compiled 3 times, with its own memory, and the middle one counts.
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
    times = np.array([[run(j, args) for j in jitted.values()] for _ in range(rounds)])
    times = times.reshape(rounds, copies, len(versions))
    ms = np.median(np.median(times, axis=0), axis=0)
    speedup = np.median(np.median(times[..., :1] / times, axis=0), axis=0)
    return tuple(dict(zip(versions, x.tolist(), strict=True)) for x in (ms, speedup))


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
