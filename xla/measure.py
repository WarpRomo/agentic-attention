"""Time attention with and without our passes, and see which kernels it runs.

    DEV=CUDA python xla/measure.py                all practice programs on the NVIDIA GPU
    DEV=CPU python xla/measure.py --held-out      the programs agents never get, on the CPU

Without passes means JAX at its best: the faster of jax.jit, and jax.jit of the program written by
hand with JAX's own attention function (BY_HAND in programs.py). On NVIDIA that includes cuDNN's
kernel.
"""

import argparse
import importlib
import json
import re
import statistics
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import jax  # noqa: E402
import numpy as np  # noqa: E402

import compiler  # noqa: E402
import programs  # noqa: E402
from improve import quiet  # noqa: E402
from judging import take_turns  # noqa: E402

AT_ONCE = 40  # ms. Waiting for the GPU takes over 1 ms by itself, so we time many calls in a row


def compiled(fn, args, passes):
    """(the compiled program, its code, the passes that changed it)"""
    program = compiler.change(fn, passes, False, args, {}) if passes else fn
    fired = list(compiler.fired) if passes else []
    ready = jax.jit(program).lower(*args).compile()
    return ready, ready.as_text(), fired


def run(program, args, calls=1):
    """ms for one call, when that many are started right after each other."""
    begin = time.perf_counter()
    found = [program(*args) for _ in range(calls)]
    jax.block_until_ready(found)
    return (time.perf_counter() - begin) * 1000 / calls


def calls_for(program, args):
    for _ in range(3):
        ms = run(program, args, 4)
    return max(1, min(64, round(AT_ONCE / ms)))


def plain_ways(fn, args):
    """{how: (program, its code, [])}: every way without passes."""
    found = {"as it is": compiled(fn, args, [])}
    for i, way in enumerate(programs.BY_HAND.get(fn, []), 1):
        found[f"by hand {i}"] = compiled(way, args, [])
    return found


def best_plain(fn, args):
    """(program, code, []) of the fastest way without passes."""
    ways, ms = plain_ways(fn, args), {}
    for name, (program, *_) in ways.items():
        calls = calls_for(program, args)
        ms[name] = statistics.median(run(program, args, calls) for _ in range(5))
    return ways[min(ms, key=ms.get)]


def timed(ways, args, warm_up=0.5, rounds=12):
    """{name: ms} and {name: speedup over the first}, for compiled programs."""
    runs = {(name, 0): partial(run, way, args, calls_for(way, args)) for name, way in ways.items()}
    return take_turns(runs, list(ways), 1, warm_up, rounds)


def measure(fn, shapes, versions):
    """Time each version (a list of passes). Returns {name: ms} and {name: speedup over the first}.
    [] means the fastest way without passes, and None the same code without them."""
    args, ways = programs.inputs(shapes), {}
    for name, passes in versions.items():
        plain = passes == []
        ways[name] = (best_plain(fn, args) if plain else compiled(fn, args, passes or []))[0]
    return timed(ways, args)


def steps(fn, shapes, passes):
    """Each kernel of a program, in order: its name, time, code, and which passes were at work."""
    args = programs.inputs(shapes)
    return steps_of(compiled(fn, args, passes) if passes else best_plain(fn, args), args)


def steps_of(found, args, launches=20):
    """steps for what compiled() returned"""
    program, code, by = found
    run(program, args, 3)
    with tempfile.TemporaryDirectory() as folder:
        with jax.profiler.trace(folder):
            run(program, args, launches)
        [file] = Path(folder).rglob("*.xplane.pb")
        seen = jax.profiler.ProfileData.from_file(str(file))
    times = {}
    for plane in seen.planes:
        for line in plane.lines:
            for event in line.events:
                about = dict(event.stats)
                if name := about.get("hlo_op"):
                    times.setdefault(name, []).append(event.duration_ns / 1e6)
    found = []
    for name, own in parts_of(code).items():
        if name in times:
            ms = sum(times[name]) / launches
            found.append(dict(name=name, ms=ms, passes=by, code=own, lanes=[], ending="hlo"))
    if not found:
        raise RuntimeError("The profiler saw no steps")
    return found


def parts_of(code):
    """{step: its line, and what it does inside} for the main function of a compiled program."""
    code = re.sub(r", (?:metadata|backend_config)={.*", "", code)
    inside = dict(re.findall(r"^%(\S+) \(.*?\n(.*?)^}", code, flags=re.M | re.S))
    main, found = code.split("\nENTRY", 1)[1], {}
    for line in main.splitlines():
        if name := re.match(r"\s*(?:ROOT )?%(\S+) = ", line):
            calls = re.search(r"(?:calls|to_apply)=%([\w.-]+)", line)
            body = inside.get(calls[1], "") if calls else ""
            found[name[1]] = f"{line.strip()}\n{body}".strip()
    return found


def same_code(fn, shapes, first, second):
    """Do two lists of passes compile a program to exactly the same code?"""
    args = programs.inputs(shapes)
    found = [re.sub(r", metadata={.*", "", compiled(fn, args, x)[1]) for x in (first, second)]
    return found[0].split("\n", 1)[1] == found[1].split("\n", 1)[1]  # the first line has its name


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--passes", type=Path, help="a folder. Default: passes/ next to this file")
    parser.add_argument("--held-out", action="store_true", help="the programs agents never get")
    parser.add_argument("--only", nargs="*", help="names of programs")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--again", action="store_true", help="ours twice, which shows the noise")
    a = parser.parse_args()
    passes = compiler.saved(a.passes) if a.passes else compiler.saved()
    suite = programs.PRACTICE | programs.ALL_FAMILIES
    if a.held_out:
        suite = importlib.import_module("held_out").HELD_OUT
    results, disturbed = {}, []
    print(f"ms on {programs.CHIP:20}   jax.jit   by hand      ours  passes that changed it")
    for name, (fn, shapes) in suite.items():
        if a.only and name not in a.only:
            continue
        args = programs.inputs(shapes)
        ways = {how: way[0] for how, way in plain_ways(fn, args).items()}
        ways["ours"], _, by = compiled(fn, args, passes)
        if a.again:
            ways["ours, again"] = compiled(fn, args, passes)[0]
        before = quiet()
        ms = {how: round(t, 4) for how, t in timed(ways, args)[0].items()}
        if not (before and quiet()):
            print(f"{name:26} doesn't count, because something else used the GPU", flush=True)
            disturbed.append(name)
            continue
        results[name] = ms | {"passes": by}
        hand = min((t for how, t in ms.items() if how.startswith("by hand")), default=None)
        row = (ms["as it is"], hand, ms["ours"])
        text = "".join("         -" if t is None else f"{t:10.3f}" for t in row)
        print(f"{name:26}{text}  {' '.join(by) or '-'}", flush=True)
    if a.json:
        a.json.write_text(json.dumps(results, indent=1) + "\n")
    raise SystemExit(bool(disturbed))


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    main()
