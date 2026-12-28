"""Evaluate the compiler on one chip, and write everything to results/<chip>.json.

    python evaluate.py --chip intel --quick              about a minute: a few programs, no saving
    python evaluate.py --chip intel                      everything, on the practice programs
    python evaluate.py --chip intel --torch <python>     adds PyTorch, from its own environment
    python evaluate.py --chip intel --held-out           the programs agents never saw. Run it last.

correct   right answers for every type, at odd sizes, in 16 and 32 bits, and with nasty inputs
fast      wall-clock time next to plain tinygrad, its BEAM search and PyTorch
lean      lines per pass, and what is lost when it's switched off
beam      tinygrad's own search, with --only beam. It can take an hour
history   every saved version of the passes, timed again in the same way
"""

import argparse
import contextlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEVICES = {"intel": "CL", "nvidia": "CUDA"}
TORCH = {"intel": "xpu", "nvidia": "cuda"}


# ---- correct


def nasty(fn, shapes, passes, kind):
    """Inputs that break careless passes. Where plain tinygrad has a number, ours must have one too.

    Our numbers must be about as close to the 32-bit answer as plain tinygrad's are. Where plain
    overflows its 16 bits, ours may still get a number, if it's the right one.
    """
    import numpy as np
    from tinygrad import Tensor, dtypes

    import compiler
    import measure

    values = [np.random.default_rng(i).normal(size=s).astype("f2") for i, s in enumerate(shapes)]
    if kind in ("large", "huge"):  # sums close to what fits in 16 bits, and sums far beyond it
        values = [v * (20 if kind == "large" else 200) for v in values]
    elif kind == "infinity":
        values[0].flat[3], values[1].flat[5] = np.inf, -np.inf
    elif kind == "nan":
        values[1].flat[7] = np.nan
    elif kind == "zeros":
        values = [v * 0 for v in values]
    args = [Tensor(v, dtype=dtypes.half).realize() for v in values]
    plain = measure.answer(fn, args)
    exact = measure.answer(fn, [x.cast(dtypes.float).realize() for x in args])
    with compiler.use(passes):
        ours = measure.answer(fn, args)
    has_plain, has_ours = np.isfinite(plain), np.isfinite(ours)
    if (has_plain & ~has_ours).any() or not np.isfinite(exact[has_ours]).all():
        return False
    # 16 bits are inexact at this scale for everyone, so compare both with the 32-bit answer.
    plain_error = np.abs(plain - exact)[has_plain].max(initial=0)
    size = np.abs(exact[has_ours]).max(initial=0)
    limit = 1.5 * plain_error + 1e-3 * size + 1e-3
    return bool(np.all(np.abs(ours - exact)[has_ours] <= limit))


def correct(suite, passes, quick=False):
    import measure
    import programs

    checks = []
    for name, (fn, shapes) in suite.items():
        for dtype in (programs.dtypes.half, programs.dtypes.float):
            r = measure.check(fn, shapes, passes, dtype)
            checks.append(dict(program=name, kind=str(dtype).split(".")[-1], right=r["right"]))
    for name, (fn, shapes) in {} if quick else programs.EDGES.items():
        for kind in ("normal", "large", "huge", "infinity", "nan", "zeros"):
            checks.append(dict(program=name, kind=kind, right=nasty(fn, shapes, passes, kind)))
    return checks


# ---- fast


def fast(suite, ways, copies=3):
    """Median wall-clock ms per program and way. A way is (passes, BEAM width).

    suite: {name: (function, shapes of its inputs, or the inputs themselves)}
    """
    import gc

    from tinygrad import Device, Tensor, TinyJit
    from tinygrad.helpers import Context

    import compiler
    import programs
    from torch_times import alternate

    device, results = Device[Device.DEFAULT], {}
    for name, (fn, shapes) in suite.items():
        gc.collect()
        device.allocator.free_cache()
        args = shapes if isinstance(shapes[0], Tensor) else programs.inputs(shapes)
        runs, compiling = {}, {}
        for way, (passes, beam) in ways.items():
            search = Context(BEAM=beam) if beam else contextlib.nullcontext()
            with compiler.use(passes), search:
                for copy in range(copies):  # each with its own memory, see measure.py
                    begin, jitted = time.time(), TinyJit(fn)
                    for _ in range(3):
                        jitted(*args)
                    device.synchronize()
                    compiling.setdefault(way, round(time.time() - begin, 2))

                    def call(jitted=jitted, args=args):
                        jitted(*args)
                        device.synchronize()

                    runs[way, copy] = call
        ms = alternate(runs)
        middle = {w: statistics.median(ms[w, c] for c in range(copies)) for w in ways}
        results[name] = {w: round(t, 4) for w, t in middle.items()}
        results[name]["compile_seconds"] = compiling
        results[name]["spread"] = {  # the fastest and slowest of the copies
            w: [round(f(ms[w, c] for c in range(copies)), 4) for f in (min, max)] for w in ways
        }
        print(f"{name:26}" + "".join(f"  {w} {t:.3f}" for w, t in middle.items()), flush=True)
        runs.clear()
    return results


def torch_times(python, chip, held_out):
    command = [python, str(HERE / "torch_times.py"), TORCH[chip]] + ["--held-out"] * held_out
    done = subprocess.run(command, cwd=HERE, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"PyTorch failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.splitlines()[-1])


# ---- lean


def lean(suite, folder):
    """How much slower each program gets when a pass is switched off."""
    from tinygrad import Device

    import compiler
    import measure
    from improve import average, lines

    passes, table = compiler.saved(folder), {}
    for p in [p for p in passes if Device.DEFAULT in p.CHIPS]:
        # Passes that build on this one go off with it.
        off = {p.__name__} | {q.__name__ for q in passes if p.__name__ in getattr(q, "NEEDS", [])}
        both = {"without": [q for q in passes if q.__name__ not in off], "with": passes}
        gain = {n: round(measure.measure(*suite[n], both)[1]["with"], 3) for n in suite}
        count = len(Path(p.__file__).read_text(encoding="utf-8").splitlines())
        table[p.__name__] = dict(
            lines=count, average=round(average(gain), 3), gain=gain, off=sorted(off)
        )
        print(
            f"{p.__name__:16}{count:4} lines  {table[p.__name__]['average']:.2f}x  {gain}",
            flush=True,
        )
    return dict(lines=lines(folder), passes=table)


# ---- how the compiler grew

# These passes recognise attention itself (a softmax, or its mask). The others are rules for loops.
ABOUT_ATTENTION = {"one_kernel", "skip_masked", "even_sizes"}


def history(suite, folder):
    """Every saved version, and the last one without the passes that know about attention."""
    import compiler
    from improve import lines

    found = {}
    for version in sorted((HERE / "history").iterdir()):
        print(version.name, flush=True)
        times = fast(suite, {"plain": ([], 0), "ours": (compiler.saved(version), 0)})
        found[version.name] = dict(lines=lines(version), ms=times)
    rules = [p for p in compiler.saved(folder) if p.__name__ not in ABOUT_ATTENTION]
    count = sum(len(Path(p.__file__).read_text(encoding="utf-8").splitlines()) for p in rules)
    print("loop rules only", flush=True)
    times = fast(suite, {"plain": ([], 0), "ours": (rules, 0)})
    return found | {"loop rules only": dict(lines=count, ms=times)}


# ---- all of it


def versions(chip):
    import importlib.metadata

    found = {
        "tinygrad": importlib.metadata.version("tinygrad"),
        "python": platform.python_version(),
    }
    if chip == "nvidia":
        ask = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        found["gpu"] = subprocess.run(ask, capture_output=True, text=True).stdout.strip()
    else:
        import pyopencl

        gpus = [d for p in pyopencl.get_platforms() for d in p.get_devices()]
        found["gpu"] = next(f"{d.name}, {d.driver_version}" for d in gpus if "Intel" in d.name)
    return found | {"system": platform.platform()}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--chip", choices=list(DEVICES), required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--beam", type=int, default=2, help="BEAM width, for --only beam. Slow")
    parser.add_argument("--torch", metavar="PYTHON", help="a Python that has PyTorch")
    parser.add_argument("--passes", type=Path, default=HERE / "passes")
    parser.add_argument("--only", nargs="+", choices=["correct", "fast", "lean", "history", "beam"])
    a = parser.parse_args()
    os.environ["DEV"] = DEVICES[a.chip]

    import compiler
    import programs

    compiler.open_chip(a.chip)

    suite = programs.PRACTICE
    if a.held_out:
        from held_out import HELD_OUT as suite
    if a.quick:
        suite = {n: suite[n] for n in ("causal", "linear")}
    parts = a.only or (
        ["correct", "fast"]
        if a.quick
        else ["correct", "fast", "history"] + ["lean"] * (not a.held_out)
    )
    passes, result = compiler.saved(a.passes), {}
    if "correct" in parts:
        checks = result["correct"] = correct(
            suite if a.held_out else programs.SMALL, passes, a.quick
        )
        wrong = [f"{c['program']} ({c['kind']})" for c in checks if not c["right"]]
        print(f"{len(checks) - len(wrong)} of {len(checks)} checks right. {', '.join(wrong)}")
    if "fast" in parts:
        ways = {"plain": ([], 0), "ours": (passes, 0)}
        result["fast"] = fast(suite, ways, copies=1 if a.quick else 3)
        if a.torch:
            for name, ms in torch_times(a.torch, a.chip, a.held_out).items():
                if name in result["fast"]:
                    result["fast"][name]["torch"] = ms
    if "lean" in parts:
        result["lean"] = lean(suite, a.passes)
    if "beam" in parts:  # one program at a time, saved as it goes, because searching takes long
        ways = {"beam": ([], a.beam), "ours": (passes, 0)}
        result["beam"] = {"width": a.beam, "ms": {}}
        for name in suite:
            result["beam"]["ms"] |= fast({name: suite[name]}, ways, copies=1)
            save(a, result, parts)
    if "history" in parts:
        result["history"] = history(suite, a.passes)
    if a.quick:
        return
    save(a, result, parts)


def save(a, result, parts):
    result["versions"] = versions(a.chip)
    command = " ".join(["python", "evaluate.py", *sys.argv[1:]])
    if a.torch:
        command = command.replace(a.torch, "<python with PyTorch>")
    path = HERE / "results" / f"{a.chip}{'-held-out' if a.held_out else ''}.json"
    path.parent.mkdir(exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    result["commands"] = old.get("commands", {}) | dict.fromkeys(parts, command)
    path.write_text(json.dumps(old | result, indent=1) + "\n")
    print(f"Saved to {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
