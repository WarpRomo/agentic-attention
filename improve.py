"""The handoffs between the compiler and an agent.

compiler -> agent    report.md: where the time goes, the slowest step, which passes acted on it
agent -> compiler    an edited copy of passes/, or "nothing worth doing"
compiler             checks the answers, times it, and accepts it or sends it back with the reason

loop.py runs this. An agent hands in its work with:

    python improve.py hand-in <its folder>
    python improve.py nothing <its folder> "why"
"""

import argparse
import contextlib
import fcntl
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHIPS = {
    "CL": "an Intel laptop GPU (Core Ultra 7 255HX, 16 lanes, no matrix units), through OpenCL",
    "CUDA": "an NVIDIA RTX 5060 laptop GPU (Blackwell, 32 lanes, 8 GB), through CUDA",
}
FASTER = 1.03  # accept a change that makes the practice programs this much faster on average,
FEWER = 10  # or saves this many lines without making them slower,
SLOWEST = 0.97  # as long as no single program gets slower than this.
RANDOM = 40  # random programs to check, new ones for every hand-in
NOISE = 0.02  # a result this close to a limit, on either side, is timed again
SETUPS = {  # how many times an agent can hand in, whether it hears back, whether it gets lessons
    "one-shot": (1, False, False),
    "handoffs": (3, True, False),
    "memory": (3, True, True),
}


def lines(folder):
    return sum(len(p.read_text(encoding="utf-8").splitlines()) for p in Path(folder).glob("*.py"))


def can_open(chip):
    command = [
        sys.executable,
        "-c",
        "import sys, tinygrad; tinygrad.Device[sys.argv[1]]",
        chip,
    ]
    return subprocess.run(command, capture_output=True).returncode == 0


@contextlib.contextmanager
def gpu(run):
    """One at a time, or they'd slow each other down."""
    with open(run.parent / "gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def average(speedups):
    return math.exp(sum(map(math.log, speedups.values())) / len(speedups))


# ---- compiler -> agent


def report(name, found, passes, before_ms):
    """Where the time goes, in a form an agent (or a person) can act on."""
    total = sum(s["ms"] for s in found)
    slowest = max(found, key=lambda s: s["ms"])
    text = f"# Compiler report: `{name}`\n\n"
    text += f"Plain tinygrad takes {before_ms:.2f} ms, and with our passes {total:.2f} ms.\n\n"
    text += "| Step | Time | Share | Passes that changed it |\n|---|---|---|---|\n"
    for i, s in enumerate(found, 1):
        by = ", ".join(s["passes"]) or "none"
        text += f"| {i}. `{s['name']}` | {s['ms']:.3f} ms | {s['ms'] / total:.0%} | {by} |\n"
    asleep = [p for p in passes if p not in slowest["passes"]]
    text += f"\nThe slowest step is `{slowest['name']}`. These passes left it alone: "
    text += f"{', '.join(asleep) or 'none'}.\n\nIts code"
    code = slowest["code"]
    if len(code) > 9000:
        code = f"{code[:6000]}\n\n... {len(code) - 9000} characters left out ...\n\n{code[-3000:]}"
    return f"{text}:\n\n```\n{code}\n```\n"


def report_broken(broken):
    """The checks that the current passes fail, for {chip: what is wrong}."""
    text = (
        "# Compiler report: some checks fail\n\nThese are failures of the passes you're getting. "
    )
    text += "`checks.py` has the programs. Plain tinygrad gets all of them right.\n"
    for chip, problems in broken.items():
        text += f"\n**{chip}**, {len(problems)} checks:\n\n"
        text += "".join(f"- {' '.join(p.split())[:400]}\n" for p in problems[:20])
        text += f"- ... and {len(problems) - 20} more\n" * (len(problems) > 20)
    return text


def hand_off(run, chip, name, text, setup, passes_from, lessons=HERE / "lessons.md", more=None):
    """Make the agent's folder. It gets copies, so nothing it does there can break the compiler."""
    run.mkdir(parents=True, exist_ok=True)
    folder = run / f"handoff-{len(list(run.glob('handoff-*'))) + 1:02}"
    tries, hears_back, gets_lessons = SETUPS[setup]
    folder.mkdir()
    shutil.copytree(passes_from, folder / "passes")
    shutil.copytree(passes_from, folder / "before")
    for file in ("compiler.py", "programs.py", "measure.py", "checks.py"):
        shutil.copy(HERE / file, folder)
    if gets_lessons:
        shutil.copy(lessons, folder / "lessons.md")
    (folder / "report.md").write_text(text, encoding="utf-8")
    job = dict(chip=chip, program=name, setup=setup, tries=tries, hears_back=hears_back)
    job |= more or {}
    (folder / "job.json").write_text(json.dumps(job))
    prompt = (HERE / "prompt.md").read_text(encoding="utf-8")
    memory = "- `lessons.md`: what earlier agents learned. Read it before you plan anything.\n"
    back = f"You can hand in {tries} times. If it isn't accepted, you hear exactly why."
    tinygrad = Path(importlib.util.find_spec("tinygrad").origin).parent
    fill = dict(tinygrad=tinygrad, chip=CHIPS[chip], device=chip, folder=folder, here=HERE)
    fill |= dict(lessons=memory if gets_lessons else "", program=name)
    fill |= dict(back=back if hears_back else "You can hand in once, and won't hear how it did.")
    repair = "**First job: repair.** The passes you're getting fail some checks, and `report.md` "
    repair += "lists them. Fix the cause in the passes. This time a hand-in is accepted when every "
    repair += "check passes and no program gets slower, even if nothing gets faster.\n\n"
    fill |= dict(repair=repair if job.get("broken") else "")
    (folder / "prompt.md").write_text(prompt.format(**fill), encoding="utf-8")
    return folder


def decision(folder):
    path = folder / "decision.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---- agent -> compiler


def test(passes, before):
    """Time a set of passes on the current chip. Runs in its own process."""
    import compiler
    import measure
    import programs

    new, old = compiler.saved(passes), compiler.saved(before)
    result = {}
    for name, (fn, shapes) in programs.PRACTICE.items():
        ms, _ = measure.measure(fn, shapes, {"plain": [], "before": old, "after": new})
        if measure.same_code(fn, shapes, old, new):  # then any difference is noise
            ms["after"] = ms["before"]
        result[name] = {k: round(v, 4) for k, v in ms.items()}
    print("RESULT " + json.dumps(result))


def check_on(chip, passes, seed):
    """Every check in checks.py. Returns how many there were, and what went wrong."""
    import checks

    return checks.in_parallel(chip, passes, RANDOM, seed)


def time_on(chip, after, before):
    """Run test() on a chip, in a new process. Returns the times, or what went wrong."""
    command = [sys.executable, __file__, "test", str(after), str(before)]
    env = os.environ | {"DEV": chip}
    try:
        done = subprocess.run(
            command, cwd=HERE, env=env, capture_output=True, text=True, timeout=900
        )
    except subprocess.TimeoutExpired:
        return None, "Stopped after 15 minutes."
    output = (done.stdout + done.stderr).splitlines()
    found = [json.loads(x[7:]) for x in output if x.startswith("RESULT ")]
    if found:
        return found[0], None
    return None, "\n".join(x for x in output if not x.startswith("compiling"))[-3000:]


def gains(times):
    return {program: t["before"] / t["after"] for program, t in times.items()}


def too_close(times):
    """Is a result within timing noise of a limit, on either side?"""
    found = gains(times)
    near = any(abs(g - SLOWEST) <= NOISE for g in found.values())
    return near or abs(average(found) - FASTER) <= NOISE


def judge(work, after=None):
    """Try the agent's passes on every chip they are for. Returns a record of what happened."""
    after, before = after or work / "passes", work / "before"
    job = json.loads((work / "job.json").read_text())
    here, broken = job.get("chips", list(CHIPS)), job.get("broken", [])
    texts = {}
    for name in {p.name for folder in (before, after) for p in folder.glob("*.py")}:
        both = [folder / name for folder in (before, after)]
        texts[name] = [p.read_text(encoding="utf-8") if p.exists() else "" for p in both]
    changed = {f: t for f, t in texts.items() if t[0] != t[1]}
    touched = dict(changed)
    # A pass can use code from another pass, so then it changes too, maybe on another chip.
    for _ in texts:
        for f, t in texts.items():
            if any(Path(name).stem in side for name in touched for side in t):
                touched = touched | {f: t}
    chips = [c for c in CHIPS if any(f'"{c}"' in side for t in touched.values() for side in t)]
    missing = [c for c in chips if c not in here]
    chips = [c for c in CHIPS if c in here and changed and (c in chips or c in broken)]
    record = dict(changed=sorted(changed), chips={}, lines=[lines(before), lines(after)])
    record["not_checked_on"] = missing  # chips this computer doesn't have
    if not changed:
        reason = "No pass was added, changed or removed."
        return record | dict(accepted=False, kind="no change", reason=reason)
    if not chips:
        reason = "The change is only for chips this computer doesn't have."
        return record | dict(accepted=False, kind="no change", reason=reason)
    record["checks"] = dict(first_random_program=(seed := random.randrange(10**6)), count={})
    for chip in chips:  # right answers first. Speed doesn't matter without them.
        record["checks"]["count"][chip], problems = check_on(chip, after, seed)
        if problems:
            shown = "\n".join(problems[:8])
            reason = f"Wrong on {chip} in {len(problems)} checks (see checks.py):\n{shown}"
            return record | dict(accepted=False, kind="wrong answers", reason=reason)
    for chip in chips:
        times, problem = time_on(chip, after, before)
        if times and too_close(times):  # the same rule for everyone: time it again, and that counts
            record.setdefault("first_timing", {})[chip] = times
            times, problem = time_on(chip, after, before)
        if times is None:
            reason = f"It failed on {chip}:\n{problem}"
            return record | dict(accepted=False, kind="crashed", reason=reason)
        record["chips"][chip] = times
    results = record["chips"]
    record["speedup"] = {c: round(average(gains(t)), 4) for c, t in results.items()}
    record["over_plain"] = {
        c: round(average({p: t["plain"] / t["after"] for p, t in times.items()}), 4)
        for c, times in results.items()
    }
    rows = [(c, p, t, t["before"] / t["after"]) for c, r in results.items() for p, t in r.items()]
    slower = [f"{p} on {c}: {gain:.2f}x" for c, p, _, gain in rows if gain < SLOWEST]
    table = "\n".join(
        f"{c:5}{p:24}{t['before']:8.2f} ms -> {t['after']:.2f} ms  {gain:.2f}x"
        for c, p, t, gain in rows
    )
    best, worst = max(record["speedup"].values()), min(record["speedup"].values())
    saves = record["lines"][0] - record["lines"][1] >= FEWER and worst >= 0.99
    if slower:
        kind, reason = "slower", f"Something got slower: {', '.join(slower)}."
    elif best >= FASTER or saves:
        kind, reason = "accepted", "Accepted."
    elif broken:
        kind, reason = "accepted", "Accepted: every check passes now."
    else:
        kind = "too little gain"
        reason = f"Not enough gain: {best:.3f}x on average, and it needs {FASTER}x."
    return record | dict(accepted=kind == "accepted", kind=kind, reason=f"{reason}\n{table}")


def hand_in(folder):
    job = json.loads((folder / "job.json").read_text())
    if decision(folder):
        return "This handoff is finished. Stop here."
    if not (folder / "idea.txt").exists():
        return "First write your idea in idea.txt, as one plain line."
    history = folder / "tries.jsonl"
    with gpu(folder.parent):
        number = len(history.read_text().splitlines()) + 1 if history.exists() else 1
        kept = folder / f"try-{number}"
        shutil.rmtree(kept, ignore_errors=True)  # from a hand-in that was interrupted
        shutil.copytree(folder / "passes", kept)
        record = judge(folder, kept)
    idea = (folder / "idea.txt").read_text(encoding="utf-8").strip().splitlines()[0]
    record |= dict(number=number, idea=idea, time=time.strftime("%Y-%m-%d %H:%M:%S %z"))
    with open(history, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
    left = job["tries"] - number
    if record["accepted"] or left <= 0:
        finish(folder, record)
    if not job["hears_back"]:
        return "Received. That was your one hand-in, so you're done."
    if record["accepted"]:
        return record["reason"]
    return f"{record['reason']}\n" + (
        f"You can hand in {left} more times." if left else "No more tries."
    )


def finish(folder, record):
    job = json.loads((folder / "job.json").read_text())
    text = json.dumps(record | dict(handoff=folder.name, **job), indent=1)
    with (
        contextlib.suppress(FileExistsError),
        open(folder / "decision.json", "x") as file,
    ):
        file.write(text + "\n")  # the first decision counts, also if a late hand-in comes after it


def used(folder, tokens):
    """Note how many tokens the agent used, for the log."""
    finished = decision(folder) | dict(tokens=tokens)
    (folder / "decision.json").write_text(json.dumps(finished, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand-in").add_argument("folder", type=Path)
    c = commands.add_parser("nothing")
    c.add_argument("folder", type=Path)
    c.add_argument("why")
    c = commands.add_parser("used", help="note an agent's token use")
    c.add_argument("folder", type=Path)
    c.add_argument("tokens", type=int)
    c = commands.add_parser("test")
    c.add_argument("passes")
    c.add_argument("before")
    a = parser.parse_args()
    if a.command == "hand-in":
        print(hand_in(a.folder.resolve()))
    elif a.command == "nothing":
        finish(
            a.folder.resolve(),
            dict(accepted=False, kind="no idea", reason=f"Nothing worth doing: {a.why}"),
        )
    elif a.command == "used":
        used(a.folder.resolve(), a.tokens)
    else:
        test(a.passes, a.before)
