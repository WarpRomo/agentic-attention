"""Build fast kernels for an attention function. With --improve, an agent helps the compiler.

    python build.py causal --chip intel                      one of the functions in programs.py
    python build.py mine.py:attend --shapes 1x8x512x64 1x8x512x64 1x8x512x64 --chip nvidia
    python build.py causal --chip intel --improve            hand the slowest step to an agent

Without --improve it only uses the passes in passes/. No agent, no search, a few seconds.
"""

import argparse
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEVICES = {"intel": "CL", "nvidia": "CUDA"}


def build(name, fn, shapes, passes_from, out=None):
    """Compile, time each step, and save the code. Returns the steps and plain tinygrad's time."""
    import compiler
    import measure

    passes = compiler.saved(passes_from)
    plain = sum(s["ms"] for s in measure.steps(fn, shapes, []))
    steps = measure.steps(fn, shapes, passes)
    total = sum(s["ms"] for s in steps)
    print(f"\n{name}: {plain:.2f} ms in plain tinygrad, {total:.2f} ms here ({plain / total:.2f}x)")
    for i, s in enumerate(steps, 1):
        by = ", ".join(s["passes"]) or "-"
        print(f"  step {i}  {s['ms']:8.3f} ms  {s['ms'] / total:4.0%}  {by}")
        if out:
            out.mkdir(parents=True, exist_ok=True)
            ending = "cl" if "__kernel" in s["code"] else "ptx"
            (out / f"step{i}.{ending}").write_text(s["code"])
    if out:
        print(f"The code is in {out}")
    return steps, plain, passes


def find(what, shapes):
    if ":" not in what:
        import programs

        return programs.PRACTICE[what]
    import compiler

    path, function = what.rsplit(":", 1)
    return getattr(compiler.load(path), function), [tuple(map(int, s.split("x"))) for s in shapes]


def improve(name, fn, shapes, chip, run, setup="memory", agent="wait", passes=HERE / "passes"):
    """One handoff: report to an agent, wait for its passes, keep them if the compiler accepts."""
    import improve as handoffs

    open_ones = [f for f in sorted(run.glob("handoff-*")) if handoffs.decision(f) is None]
    if open_ones:  # it was stopped halfway, so carry on with that one
        folder = open_ones[-1]
    else:
        steps, plain, used = build(name, fn, shapes, passes)
        text = handoffs.report(name, steps, used, plain)
        folder = handoffs.hand_off(run, chip, name, text, setup, passes)
    result = handoffs.wait_for(folder, agent)
    if result is None:
        return print("No answer yet. Run the same command again to keep waiting.")
    print(f"\nThe agent's idea: {result.get('idea', '-')}\nThe compiler says: {result['reason']}")
    if result["accepted"]:
        for old in passes.glob("*.py"):
            old.unlink()
        for new in (folder / f"try-{result['number']}").glob("*.py"):
            shutil.copy(new, passes)
        print(f"Changed: {', '.join(result['changed'])}")
        build(name, fn, shapes, passes, HERE / "out" / name)
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("attention", help="a name from programs.py, or file.py:function")
    parser.add_argument("--chip", choices=list(DEVICES), required=True)
    parser.add_argument("--shapes", nargs="+", help="one per input, like 1x8x512x64")
    parser.add_argument("--improve", action="store_true")
    parser.add_argument("--agent", choices=["wait", "claude"], default="wait")
    parser.add_argument("--setup", choices=["one-shot", "handoffs", "memory"], default="memory")
    parser.add_argument("--run", default="mine", help="name of the run, in work/")
    parser.add_argument("--passes", type=Path, default=HERE / "passes")
    a = parser.parse_args()
    os.environ["DEV"] = chip = DEVICES[a.chip]
    import compiler

    compiler.open_chip(a.chip)
    name = a.attention.replace(".py:", "-").replace("/", "-")
    fn, shapes = find(a.attention, a.shapes)
    if a.improve:
        run = HERE / "work" / a.run
        improve(name, fn, shapes, chip, run, a.setup, a.agent, a.passes.resolve())
    else:
        build(name, fn, shapes, a.passes, HERE / "out" / name)


if __name__ == "__main__":
    main()
