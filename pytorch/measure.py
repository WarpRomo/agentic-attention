"""Time attention with and without our passes, and see which kernels it runs.

    python pytorch/measure.py                all practice programs
    python pytorch/measure.py --held-out     the programs agents never get

Without passes means PyTorch at its best: the fastest of the plain code, torch.compile, and the
program written by hand with PyTorch's own attention functions (BY_HAND in programs.py), also with
and without torch.compile. max-autotune only runs with --tuned.
"""

import argparse
import importlib
import json
import re
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch._inductor.graph import GraphLowering

sys.path.append(str(Path(__file__).resolve().parent.parent))
import compiler  # noqa: E402
import programs  # noqa: E402
from improve import quiet  # noqa: E402
from judging import take_turns  # noqa: E402

codes = []  # what torch.compile wrote, one text per graph
torch.set_grad_enabled(False)


def keep_code(codegen=GraphLowering.codegen):
    def keeping(self):
        found = codegen(self)
        codes.append(found[0].value)
        return found

    return keeping


GraphLowering.codegen = keep_code()


def compiled(fn, args, passes):
    """(the compiled program, its code, the passes that changed it)"""
    codes.clear()
    program = compiler.compile(compiler.fresh(fn), passes)
    program(*args)
    return program, "\n".join(codes), list(compiler.fired)


def run(program, args):
    """ms until the answer is there."""
    torch.cuda.synchronize()
    begin = time.perf_counter()
    program(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) * 1000


def plain_ways(fn, shapes, args):
    """{how: (program, its code)}: every way without passes."""
    found = {"as it is": (fn, "")}
    makers = programs.BY_HAND.get(fn, [])
    hand = {f"by hand {i}": make(shapes) for i, make in enumerate(makers, 1)}
    for name, way in {"compiled": fn, **hand}.items():
        if name != "compiled":
            found[name] = way, ""
            name += ", compiled"
        found[name] = compiled(way, args, [])[:2]
    return found


def best_plain(fn, shapes, args):
    """(how, program, code) of the fastest way without passes."""
    ways = plain_ways(fn, shapes, args)
    ms = {}
    for name, (program, _) in ways.items():
        ms[name] = statistics.median([run(program, args) for _ in range(12)][2:])
    best = min(ms, key=ms.get)
    return best, *ways[best]


def measure(fn, shapes, versions, warm_up=1.5, rounds=25):
    """Time each version (a list of passes). Returns {name: ms} and {name: speedup over the first}.
    [] means the fastest way without passes, and None the same code without them."""
    torch.cuda.empty_cache()
    torch._dynamo.reset()
    args, runs = programs.inputs(shapes), {}
    for name, passes in versions.items():
        if passes == []:
            program = best_plain(fn, shapes, args)[1]
        else:
            program = compiled(fn, args, passes or [])[0]
        runs[name, 0] = partial(run, program, args)
    return take_turns(runs, list(versions), 1, warm_up, rounds)


def steps(fn, shapes, passes):
    """Each kernel of a program, in order: its name, time, code, and which passes were at work."""
    torch._dynamo.reset()
    args = programs.inputs(shapes)
    found = compiled(fn, args, passes) if passes else (*best_plain(fn, shapes, args)[1:], [])
    return steps_of(found, args)


def steps_of(found, args, launches=20):
    """steps for what compiled() returned"""
    program, code, by = found
    activities = [torch.profiler.ProfilerActivity.CUDA]
    for _ in range(3):
        program(*args)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=activities) as seen:
        for _ in range(launches):
            program(*args)
        torch.cuda.synchronize()
    events = seen.profiler.kineto_results.events()
    kernels = [e for e in events if e.activity_type() == "kernel"]
    kernels.sort(key=lambda e: e.start_ns())
    each, rest = divmod(len(kernels), launches)
    if rest or not each:
        raise RuntimeError(f"{len(kernels)} kernels in {launches} runs")
    found = []
    for i in range(each):
        name = kernels[i].name()
        ms = statistics.median(k.duration_ns() for k in kernels[i::each]) / 1e6
        own = code_of(name, code)
        found.append(dict(name=short(name), ms=ms, passes=by, code=own, lanes=[], ending="py"))
    return found


def code_of(name, code):
    """A kernel's own code. A library's kernels have none, so then it's the code that calls them."""
    for kernel, text in re.findall(
        r"^(\w+) = async_compile\.triton\(.*?'''(.*?)'''", code, re.M | re.S
    ):
        if kernel == name:
            return text.strip()
    start = code.find("def call(")
    return code[start:].strip() if start >= 0 else "a kernel from a library, called by PyTorch"


def short(name):
    """Without the types that a C++ name carries."""
    return re.sub(r"^void ", "", name.split("(")[0])[:90]


def same_code(fn, shapes, first, second):
    """Do two lists of passes compile a program to exactly the same code?"""
    args = programs.inputs(shapes)
    found = []
    for passes in (first, second):
        torch._dynamo.reset()
        found.append(compiled(fn, args, passes)[1])
    return found[0] == found[1]


def tuning():
    """max-autotune, which tries many kernels: {how: options}. Below 68 cores, PyTorch leaves its
    own matmul kernels out of it, because they take long to compile. "all kernels" has them too.
    It also turns on CUDA graphs, which copy the inputs in every run. "no graphs" turns them off."""
    mode = torch._inductor.list_mode_options("max-autotune")
    kinds = {"tuned": mode, "tuned, all kernels": mode | {"max_autotune_gemm_min_sms": 1}}
    return kinds | {
        f"{how}, no graphs": o | {"triton.cudagraphs": False} for how, o in kinds.items()
    }


def tuned(fn, ways, passes, args):
    """Add max-autotune to the ways. Returns how long the first call took for each way of
    compiling, without anything kept from before."""
    hand = {k: w for k, w in ways.items() if k.startswith("by hand") and "," not in k}
    for mode, options in tuning().items():
        for how, way in {"compiled": fn, **hand}.items():
            way = compiler.fresh(way)
            ways[f"{how}, {mode}"] = compiler.compile(way, [], options=options)
        ways[f"ours, {mode}"] = compiler.compile(compiler.fresh(fn), passes, options=options)
    timed = {k: w for k, w in ways.items() if "tuned" in k}
    timed["compiled"] = compiler.compile(compiler.fresh(fn), [])
    timed["ours"] = compiler.compile(compiler.fresh(fn), passes)
    seconds = {}
    for how, way in timed.items():
        begin = time.perf_counter()
        way(*args)
        torch.cuda.synchronize()
        seconds[how] = round(time.perf_counter() - begin, 2)
    return seconds


def working_rivals(fn, args):
    """Kernels by other people that give fn's answer, after they picked their settings."""
    from rivals import rivals

    found, right = {}, fn(*(a.double() for a in args))
    for how, way in rivals(fn).items():
        try:
            off = (way(*args) - right).abs().max().item()
        except Exception as problem:  # noqa: BLE001, it doesn't take every size
            print(f"{how}: {type(problem).__name__}: {str(problem).strip()[-200:]}", flush=True)
            continue
        print(f"{how}: at most {off:.3g} off", flush=True)
        if off < 0.05 * right.abs().max().item():
            found[how] = way
    return found


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--passes", type=Path, help="a folder. Default: passes/ next to this file")
    parser.add_argument("--held-out", action="store_true", help="the programs agents never get")
    parser.add_argument("--only", nargs="*", help="names of programs")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--again", action="store_true", help="ours twice, which shows the noise")
    parser.add_argument("--tuned", action="store_true", help="also torch.compile's slow mode")
    parser.add_argument("--rivals", action="store_true", help="also other people's: rivals.py")
    a = parser.parse_args()
    passes = compiler.saved(a.passes) if a.passes else compiler.saved()
    suite = programs.PRACTICE | programs.ALL_FAMILIES
    if a.held_out:
        suite = importlib.import_module("held_out").HELD_OUT
    results, disturbed = {}, []
    print(f"{'ms on NVIDIA':26}  as it is  compiled   by hand      ours  passes that changed it")
    for name, (fn, shapes) in suite.items():
        if a.only and name not in a.only:
            continue
        torch._dynamo.reset()
        args = programs.inputs(shapes)
        ways = {how: way[0] for how, way in plain_ways(fn, shapes, args).items()}
        ways["ours"], _, by = compiled(fn, args, passes)
        if a.again:
            ways["ours, again"] = compiled(fn, args, passes)[0]
        seconds = tuned(fn, ways, passes, args) if a.tuned else None
        if a.rivals:
            ways |= working_rivals(fn, args)
        runs = {(how, 0): partial(run, way, args) for how, way in ways.items()}
        before = quiet()
        ms = {how: round(t, 4) for how, t in take_turns(runs, list(ways), rounds=25)[0].items()}
        if not (before and quiet()):
            print(f"{name:26} doesn't count, because something else used the GPU", flush=True)
            disturbed.append(name)
            continue
        results[name] = ms | {"passes": by} | ({"compile seconds": seconds} if seconds else {})
        hand = min((t for how, t in ms.items() if how.startswith("by hand")), default=None)
        row = (ms["as it is"], ms["compiled"], hand, ms["ours"])
        text = "".join("         -" if t is None else f"{t:10.3f}" for t in row)
        print(f"{name:26}{text}  {' '.join(by) or '-'}", flush=True)
    if a.json:
        a.json.write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(bool(disturbed))


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    main()
