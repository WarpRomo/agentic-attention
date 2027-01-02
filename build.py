"""Build fast kernels for an attention function. With --improve, agents make the passes better.

    python build.py causal --chip intel                      one of the functions in programs.py
    python build.py mine.py:attend --shapes 1x8x512x64 1x8x512x64 1x8x512x64 --chip nvidia
    python build.py --improve --agent "<command>" --chip nvidia      let agents improve the passes

Without --improve it only uses the passes in passes/. No agent, no search, a few seconds.
With it, a coding agent of your choice runs in rounds, and uses up tokens (see AGENTS.md).
"""

import argparse
import os
from pathlib import Path

import compilers

HERE = Path(__file__).resolve().parent
DEVICES = {"intel": "CL", "nvidia": "CUDA", "cpu": "CPU", "npu": "NPU"}


def build(name, fn, shapes, passes_from, out=None):
    """Compile, time each step, and save the code. Returns the steps and the plain time."""
    import compiler
    import measure

    passes = compiler.saved(passes_from)
    plain = sum(s["ms"] for s in measure.steps(fn, shapes, []))
    steps = measure.steps(fn, shapes, passes)
    total = sum(s["ms"] for s in steps)
    usual = compilers.now().plain
    print(f"\n{name}: {plain:.2f} ms with {usual}, {total:.2f} ms here ({plain / total:.2f}x)")
    for i, s in enumerate(steps, 1):
        by = ", ".join(s["passes"]) or "-"
        print(f"  step {i}  {s['ms']:8.3f} ms  {s['ms'] / total:4.0%}  {by}")
        if out:
            out.mkdir(parents=True, exist_ok=True)
            ending = s.get("ending") or ("cl" if "__kernel" in s["code"] else "ptx")
            (out / f"step{i}.{ending}").write_text(s["code"])
    if out:
        print(f"The code is in {out}")
    return steps, plain, passes


def find(what, shapes):
    if ":" not in what:
        import programs

        return (programs.PRACTICE | programs.ALL_FAMILIES)[what]
    import compiler

    path, function = what.rsplit(":", 1)
    return getattr(compiler.load(path), function), [tuple(map(int, s.split("x"))) for s in shapes]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("attention", nargs="?", help="a name in programs.py, or file.py:function")
    parser.add_argument("--compiler", choices=list(compilers.ALL), default="tinygrad")
    parser.add_argument("--chip", choices=list(DEVICES), required=True)
    parser.add_argument("--shapes", nargs="+", help="one per input, like 1x8x512x64")
    parser.add_argument("--passes", type=Path, help="default: the compiler's own")
    loop = parser.add_argument_group("improving")
    loop.add_argument("--improve", action="store_true", help="without a name, it picks the targets")
    loop.add_argument("--model", help="make a whole language model faster, see models.py")
    loop.add_argument("--family", help="work on these programs, see FAMILIES in programs.py")
    loop.add_argument("--rounds", type=int, default=4)
    loop.add_argument("--max-tokens", type=int, default=1_000_000, help="0 for no limit")
    loop.add_argument("--minutes", type=float, default=90, help="for one agent")
    loop.add_argument(
        "--agent",
        help="a command, wait, harness, or claude (see AGENTS.md)",
    )
    loop.add_argument("--setup", choices=["one-shot", "handoffs", "memory"], default="memory")
    loop.add_argument("--run", help="name of the run, in work/. The same name carries on with it")
    loop.add_argument(
        "--hide", nargs="*", default=[], help="with --agent claude: files it may not read"
    )
    loop.add_argument("--allow-api-billing", action="store_true")
    a = parser.parse_args()
    compilers.use(a.compiler)
    a.passes = a.passes or compilers.now().folder / "passes"
    if DEVICES[a.chip] not in compilers.now().chips:
        parser.error(f"{compilers.now().name} isn't set up for this chip")
    if a.improve:
        if not a.agent:
            parser.error('which --agent? "<command>", wait, harness or claude, see AGENTS.md')
        return improve(a)
    if a.chip == "npu":
        parser.error("without --improve, use npu.py for the NPU")
    if not a.attention:
        parser.error("which attention? Give a name from programs.py, or file.py:function")
    os.environ["DEV"] = DEVICES[a.chip]
    import compiler

    compiler.open_chip(a.chip)
    name = a.attention.replace(".py:", "-").replace("/", "-")
    fn, shapes = find(a.attention, a.shapes)
    build(name, fn, shapes, a.passes, HERE / "out" / name)


def improve(a):
    import loop

    if a.chip == "npu":
        from npu import FAMILIES as families
    else:
        from programs import FAMILIES as families

    if a.family and a.family not in families:
        raise SystemExit(f"On this chip, --family can be {', '.join(families)}")
    loop.refuse_surprise_bills(a.agent, a.allow_api_billing)
    lessons = compilers.now().folder / "lessons.md"
    folder = HERE / "work" / (a.run or f"loop-{a.chip}")
    run = loop.Run(folder, DEVICES[a.chip], a.passes.resolve(), lessons, a.model, a.family)
    limits = a.rounds, a.max_tokens, a.minutes
    loop.improve_passes(run, a.agent, *limits, a.setup, a.attention, a.shapes, a.hide)


if __name__ == "__main__":
    main()
