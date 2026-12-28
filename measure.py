"""Time attention with and without our passes, and check that the answers are still right.

    DEV=CL python measure.py --passes intel_block_reads
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from tinygrad import Device, dtypes
from tinygrad.helpers import Context, GlobalCounters

import compiler
import programs


def run(fn, args):
    """Time on the GPU in ms, summed over the kernels it takes."""
    GlobalCounters.reset()
    with Context(DEBUG=2), contextlib.redirect_stdout(io.StringIO()):
        fn(*args).realize()
        Device[Device.DEFAULT].synchronize()
    return GlobalCounters.time_sum_s * 1000


def measure(fn, shapes, passes, repeats=7):
    """Median GPU time of plain tinygrad and of ours, taking turns, and how far off each answer is."""
    args = programs.inputs(shapes)
    exact = fn(*[a.cast(dtypes.float) for a in args]).numpy()
    times, errors = {"plain": [], "ours": []}, {}
    for turn in range(2):
        for name, which in (("plain", []), ("ours", passes)):
            with compiler.use(which):
                if turn == 0:
                    errors[name] = float(np.abs(fn(*args).numpy().astype("f4") - exact).max())
                run(fn, args)
                times[name] += [run(fn, args) for _ in range(repeats)]
    result = {name: round(float(np.median(t)), 3) for name, t in times.items()}
    result["error_plain"], result["error_ours"] = errors["plain"], errors["ours"]
    # Allow no more than a little extra rounding next to plain tinygrad in the same precision.
    result["right"] = bool(errors["ours"] <= 1.5 * errors["plain"] + 1e-3 * np.abs(exact).max())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", nargs="*", default=None, help="names in passes/, default all")
    parser.add_argument("--programs", choices=["practice", "held-out"], default="practice")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--json", type=Path)
    a = parser.parse_args()
    folder = compiler.HERE / "passes"
    paths = [folder / f"{p}.py" for p in a.passes] if a.passes is not None else sorted(folder.glob("*.py"))
    passes = [compiler.load(p) for p in paths]
    suite = programs.PRACTICE if a.programs == "practice" else programs.HELD_OUT
    results = {}
    print(f"{'':26}{'plain':>9}{'ours':>9}  speedup")
    for name, (fn, shapes) in suite.items():
        if a.only and name not in a.only:
            continue
        r = results[name] = measure(fn, shapes, passes)
        note = "" if r["right"] else f"  WRONG: off by {r['error_ours']:.2g}, plain {r['error_plain']:.2g}"
        print(f"{name:26}{r['plain']:9.2f}{r['ours']:9.2f}  {r['plain'] / r['ours']:.2f}x{note}", flush=True)
    if a.json:
        a.json.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
