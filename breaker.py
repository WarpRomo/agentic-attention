"""An agent looks for programs or numbers where a pass gives wrong answers. It doesn't fix them.

    DEV=CUDA python breaker.py start <a new folder> [--passes passes/] [--about two_halves]
    python breaker.py try <folder>        the agent hands in case.py and why.txt
    python breaker.py watch <folder> --transcript <log>    says when to stop the agent
    python breaker.py keep <folder>       afterwards: turn what it found into checks, in breaks/

With DEV=NPU, tinygrad runs on another chip and only the answers that count come from the NPU.

The loop decides what counts. A case is run in two new processes, each with its own three draws of
numbers. The plain compiler has to run it every time, and the passes have to be wrong every time.
Then it can't be luck. Every try is kept in tries.jsonl, also the ones that didn't count.

Once a case is in breaks/, checks.py runs it like any other. The loop sees that the checks changed
and starts with a repair (see broken_now in loop.py).
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import compilers
import improve
from judging import explained

HERE = Path(__file__).resolve().parent
TRIES, ENOUGH, DRAWS = 15, 3, 3  # tries per agent, finds after which it's done, draws per process
ON_NPU = "BREAK_ON_NPU"  # set while a case runs on the NPU
FILES = ("checks.py", "compiler.py", "measure.py", "models.py", "programs.py")
PROMPT = """You try to break a compiler for attention. It turns attention written in {name} into \
GPU code with a few **passes**: small rules that make it faster and must never make it wrong. Find \
a program, or numbers, for which {about} a wrong answer, a crash, or far less precision than \
{plain} gives. You don't fix anything, and speed doesn't matter.

**The chip:** {chip}

Your folder is `{folder}`:
- `passes/`: the passes. Read what they assume, and look for a case where that isn't so.
- `checks.py`: everything that is checked already, so there's no use in trying that again.
- {files}: how a pass plugs in, and the programs.

{name}'s source is in `{source}` (read only).

Write two files in your folder. `why.txt` has one plain line: what goes wrong, and why you expect \
it. `case.py` has two functions:

{example}
Then run `{command} try {inside}`. It tells you what happened, also how far off the answers were. \
It can take a few minutes, and longer while other work uses the GPU, so run it in the background \
and wait for it. You have {tries} tries, and you're done after {enough}. Use a try to \
learn something too: a case that is right shows where not to look.

What counts:
- The passes have to be wrong for every draw: another kind of number (NaN, infinity), clearly \
further off than {plain}, or one row of the answer more than 1% off where {plain} \
isn't. Or they crash and {plain} doesn't.{blamed}
- Ordinary rounding doesn't count: if moving the inputs by one unit of rounding changes the answer \
as much, the numbers themselves can't say more.
- It should be something that attention or a layer of a language model could do, with numbers that \
fit the types. Unlikely is fine. Keep it as small and plain as you can.

Rules: read only your folder and {name}'s source, run nothing but the command above and simple \
ones to read, edit and compare files in your folder, and write only there. If a command seems \
broken or stuck, stop and say so. Finding nothing is a fine result.

When you're done, write `lesson.md`: at most 4 short bullets on what you found, what you tried \
that was right after all, and where you would look next. Say what you only guess.
"""


EXAMPLES = {
    "tinygrad": """    from tinygrad import Tensor, dtypes
    import numpy as np

    def make(draw):            # the inputs. Every draw has other random numbers
        pick = np.random.default_rng(draw)
        return [Tensor(pick.normal(size=(1, 64, 96)).astype("f4")).realize()]

    def program(x): ...        # returns one Tensor, or a tuple
""",
    "pytorch": """    import torch

    def make(draw):            # the inputs, on the GPU. Every draw has other random numbers
        torch.manual_seed(draw)
        return [torch.randn(1, 64, 96, device="cuda", dtype=torch.half)]

    def program(x): ...        # returns one tensor, or a tuple
""",
}


def load(path):
    spec = importlib.util.spec_from_file_location(
        "case_" + path.parent.name.replace("-", "_"), path
    )
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    return case


def only_rounding(program, args, passes):
    """Is every row about as close as its numbers can say? We move each input by one unit of
    rounding. If the exact answer moves as much as ours is off, no 32-bit program is sure to do
    better. Plain tinygrad may still be exact by luck, for example where it only subtracts."""
    import numpy as np
    from tinygrad import Tensor, dtypes

    import checks
    import compiler

    unit = 2.0**-24 if any(a.dtype == dtypes.float for a in args) else 2.0**-11
    pick = np.random.default_rng(0)

    def moved(a):
        x = checks.widened(a, 64)
        if a.dtype not in (dtypes.half, dtypes.float):
            return x
        return Tensor(x.numpy() * (1 + unit * pick.choice([-1, 1], a.shape))).realize()

    with compiler.use(passes, strict=True):
        ours, out = checks.answer(program, args).astype("f8"), program(*args)
    length = out.shape[-1] if isinstance(out, Tensor) and out.ndim else 1
    exact = checks.answer(program, [checks.widened(a, 64) for a in args]).astype("f8")
    # More than once, because two moves can cancel each other
    tried = [checks.answer(program, [moved(a) for a in args]) for _ in range(4)]
    return explained(ours, exact, tried, length)


def problem_of(program, args, passes):
    """(what is wrong with the passes' answer or None, a note, the passes that did something if we
    know them). For tinygrad. The other compilers have it in their breaking.py."""
    import checks

    bits = 64 if os.environ.get("DEV") in ("CUDA", "PYTHON") else 32  # the Intel GPU has no 64
    problem = checks.judge(program, lambda _: args, passes, [0], by_row=True, exact_bits=bits)
    if problem and bits == 64 and only_rounding(program, args, passes):
        return None, f"Only rounding: {problem}", []
    return problem, None, []


def blame(program, args, passes, about=""):
    """(what is wrong because of the pass `about` or None, the passes that did something). Without
    a name, any pass will do."""
    from parts import PlainCrashed

    def problem(passes):
        try:
            return of_this_compiler(program, args, passes)
        except PlainCrashed:
            raise
        except Exception as crash:  # noqa: BLE001, a pass broke the compiler or the GPU code
            return f"it crashed with {type(crash).__name__}: {str(crash)[-300:]}", None, []

    of_this_compiler = problem_of
    if compilers.now().name != "tinygrad" or ON_NPU in os.environ:
        import breaking

        of_this_compiler = breaking.problem_of
    found, note, changed = problem(passes)
    if note:
        print(note, flush=True)
    if found and about and problem([p for p in passes if Path(p.__file__).stem != about])[0]:
        print(f"It's also wrong without {about}: {found}", flush=True)
        return None, changed
    return found, changed


def run(folder, draws):
    """In its own process: the case without the passes and with them, for these draws."""
    import compiler
    from parts import PlainCrashed

    case, passes, found = load(folder / "case.py"), compiler.saved(folder / "passes"), []
    about = json.loads((folder / "job.json").read_text()).get("about", "")
    for draw in draws:
        args = case.make(draw)  # if this crashes, it's no fault of the passes
        try:
            found.append(blame(case.program, args, passes, about)[0])
        except PlainCrashed as crash:
            print("RESULT " + json.dumps(dict(plain=str(crash))), flush=True)
            return
    print("RESULT " + json.dumps(dict(problems=found)), flush=True)


def outcome(folder, draws):
    command = [sys.executable, __file__, "run", str(folder), "--draws", *map(str, draws)]
    try:
        done = subprocess.run(command, cwd=HERE, capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return dict(error="It didn't finish in 4 minutes.")
    found = [x[7:] for x in done.stdout.splitlines() if x.startswith("RESULT ")]
    return json.loads(found[0]) if found else dict(error=done.stderr[-1500:])


def decide(results):
    """(does it count, what the agent hears) from what both processes found."""
    for r in results:
        if "plain" in r:
            return False, f"The plain compiler can't run this, so it doesn't count: {r['plain']}"
        if "error" in r:
            return False, f"The case itself didn't run:\n{r['error']}"
    problems = [p for r in results for p in r["problems"]]
    wrong = [p for p in problems if p]
    if not wrong:
        return False, f"The passes were right for all {len(problems)} draws."
    shown = "\n".join(f"- {p or 'right'}" for p in problems)
    if len(wrong) < len(problems):
        return False, f"Wrong for only {len(wrong)} of {len(problems)} draws:\n{shown}"
    return True, f"This counts. The passes were wrong for every draw:\n{shown}"


def use_chip(chip):
    os.environ["DEV"] = improve.host(chip)
    if chip == "NPU":
        os.environ[ON_NPU] = "1"


def tries(folder):
    path = folder / "tries.jsonl"
    return (
        [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )


def about(folder):
    """What this folder is for, as start wrote it down."""
    path = folder / "job.json"
    job = json.loads(path.read_text()) if path.exists() else {}
    return dict(enough=ENOUGH, compiler="tinygrad") | job


def attempt(folder):
    before = tries(folder)
    if sum(t["counts"] for t in before) >= about(folder)["enough"]:
        return "You're done. Write lesson.md and stop."
    if len(before) >= TRIES:
        return "No tries left. Write lesson.md and stop."
    if not (folder / "case.py").exists() or not (folder / "why.txt").exists():
        return "First write case.py and why.txt."
    with improve.gpu():
        results = [outcome(folder, range(i * DRAWS, (i + 1) * DRAWS)) for i in range(2)]
    counts, text = decide(results)
    number = len(before) + 1
    kept = folder / "tried" / str(number)
    kept.mkdir(parents=True)
    for name in ("case.py", "why.txt"):
        shutil.copy(folder / name, kept / name)
    why = (folder / "why.txt").read_text(encoding="utf-8").strip().splitlines()[0]
    note = dict(number=number, time=time.strftime("%Y-%m-%d %H:%M:%S %z"), why=why, counts=counts)
    with open(folder / "tries.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(note | dict(said=text, results=results)) + "\n")
    if sum(t["counts"] for t in tries(folder)) >= about(folder)["enough"]:
        return f"{text}\nYou're done. Write lesson.md and stop."
    return f"{text}\n{TRIES - number} tries left."


def start(folder, passes, about, chip, enough):
    now = compilers.now()
    key = os.environ.get("COMPILER", "tinygrad")
    folder.mkdir(parents=True)
    passes = passes or now.folder / "passes"
    shutil.copytree(passes, folder / "passes", ignore=shutil.ignore_patterns("__pycache__"))
    names = [n for n in FILES if (now.folder / n).exists()]
    names += ["npu.py", "npu_runner.py"] if chip == "NPU" else []
    for path in [*(now.folder / n for n in names), HERE / "judging.py", HERE / "parts.py"]:
        shutil.copy(path, folder / path.name)
    job = dict(chip=chip, about=about, compiler=key, enough=enough)
    (folder / "job.json").write_text(json.dumps(job) + "\n")
    python = os.environ.get("AGENT_PYTHON", "python")
    fill = dict(folder=improve.shown(folder), inside=folder, source=improve.shown(now.source()))
    fill |= dict(command=f"{python} {HERE}/breaker.py", tries=TRIES)
    fill |= dict(enough=f"{enough} finds with different causes" if enough > 1 else "one find")
    fill |= dict(name=now.name, plain=f"plain {now.name}", example=EXAMPLES[key])
    fill |= dict(files=", ".join(f"`{n}`" for n in names if n != "checks.py"))
    fill |= dict(about=f"the pass `{about}` gives" if about else "one of them gives")
    blamed = f" It has to come from `{about}`: what is also wrong without it doesn't count."
    fill |= dict(blamed=blamed if about else "")
    (folder / "prompt.md").write_text(PROMPT.format(chip=improve.CHIPS[chip], **fill), "utf-8")
    prompt = f"Read {improve.shown(folder)}/prompt.md and do what it says."
    return f"Start one new agent with exactly this: {prompt}"


def watch(folder, transcript, most, every=10):
    """Wait until the agent is done or has to stop: too many new tokens, or another model than the
    one in AGENT_MODEL. Notes what it used in used.json."""
    import loop

    while not (why := loop.stop_because(transcript, most, os.environ.get("AGENT_MODEL"))):
        if (folder / "lesson.md").exists():
            break
        time.sleep(every)
    note = loop.tokens_in([transcript]) | loop.made_with([transcript]) | dict(stopped=why)
    (folder / "used.json").write_text(json.dumps(note, indent=1) + "\n")
    return f"STOP THE AGENT: {why}" if why else f"It's done. {note['tokens']:,} new tokens."


def keep(folder, to=HERE / "breaks"):
    """Every find becomes a check. Somebody should first see if two of them have the same cause."""
    to.mkdir(exist_ok=True)
    names = []
    for t in tries(folder):
        if t["counts"]:
            name = f"{folder.name}-{t['number']}"
            code = (folder / "tried" / str(t["number"]) / "case.py").read_text(encoding="utf-8")
            (to / f"{name}.py").write_text(f"# {t['why']}\n{code}", encoding="utf-8")
            names.append(name)
    return f"Kept as checks: {', '.join(names) or 'nothing'}"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["start", "try", "run", "keep", "watch"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--passes", type=Path)
    parser.add_argument("--about", default="", help="only this pass")
    parser.add_argument("--enough", type=int, default=ENOUGH, help="stop after so many finds")
    parser.add_argument("--transcript", type=Path, help="for watch: the agent's own log")
    parser.add_argument("--most", type=int, default=400_000, help="for watch: new tokens")
    parser.add_argument("--draws", type=int, nargs="*", default=[0])
    a = parser.parse_args()
    folder = a.folder.resolve()
    if a.command == "start":
        print(start(folder, a.passes, a.about, os.environ.get("DEV", "CUDA"), a.enough))
        return
    job = about(folder)
    use_chip(job["chip"])
    compilers.use(job["compiler"])
    if a.command == "watch":
        print(watch(folder, a.transcript, a.most))
    elif a.command == "run":
        run(folder, a.draws)
    else:
        print(attempt(folder) if a.command == "try" else keep(folder))


if __name__ == "__main__":
    main()
