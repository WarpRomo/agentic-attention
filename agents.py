"""The agent step: agents look for tricks and write each one as a pass.

    python agents.py start CL --name first       make a folder and a prompt.md for each agent
    python agents.py try work/first/agent1       what an agent runs to check and time its pass
    python agents.py keep work/first/agent1 fast_softmax      save its best pass in passes/

Give each agent its prompt.md, with any coding agent you like. Tests and timings always come from
this folder, never from the agent's, and every try is logged in attempts.jsonl.
"""

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHIPS = {
    "CL": "an Intel laptop GPU (Core Ultra 7 255HX, Xe-LPG, 16 lanes, no matrix units), via OpenCL",
    "CUDA": "an NVIDIA RTX 5060 laptop GPU (Blackwell, 8 GB), via CUDA",
}
ANGLES = [
    "how the loops are cut up: which axes become lanes, groups or unrolled steps",
    "how memory is read, written and kept: caches, local memory, access order, wasted reads",
    "the arithmetic itself: fewer, cheaper or merged instructions, and work that is repeated",
]
WORTH_IT = 1.03  # a pass must speed up the practice programs by this much on average
TOO_SLOW = 0.97  # and may not slow any of them down more than this


def start(chip, name, angles, tries):
    run = HERE / "work" / name
    for n, angle in enumerate(angles, 1):
        folder = run / f"agent{n}"
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps({"chip": chip, "tries": tries}))
        for file in ("compiler.py", "programs.py", "measure.py", "lessons.md"):
            shutil.copy(HERE / file, folder)
        shutil.copytree(HERE / "passes", folder / "passes")
        prompt = (HERE / "prompt.md").read_text(encoding="utf-8")
        fill = dict(chip=CHIPS[chip], device=chip, angle=angle, folder=folder, here=HERE)
        (folder / "prompt.md").write_text(prompt.format(tries=tries, **fill), encoding="utf-8")
        print(folder / "prompt.md")


def test(path):
    """Runs in its own process, so a pass that crashes takes nothing else down with it."""
    import compiler
    import measure
    import programs

    new, saved = compiler.load(path), compiler.saved()
    for name, (fn, shapes) in programs.SMALL.items():
        for dtype in (programs.dtypes.half, programs.dtypes.float):
            r = measure.check(fn, shapes, [*saved, new], dtype)
            if not r["right"]:
                raise SystemExit(f"Wrong answer on small {name}, {dtype}: {r}")
    speedups = {}
    for name, (fn, shapes) in programs.PRACTICE.items():
        r = measure.check(fn, shapes, [*saved, new])
        if not r["right"]:
            raise SystemExit(f"Wrong answer on {name}: {r}")
        ms, faster = measure.measure(fn, shapes, {"before": saved, "after": [*saved, new]})
        speedups[name] = faster["after"]
        print(
            f"  {name:24}{ms['before']:8.2f} ms -> {ms['after']:.2f} ms  {faster['after']:.2f}x",
            flush=True,
        )
    print("RESULT " + json.dumps(speedups))


def attempt(folder):
    job, log = json.loads((folder / "job.json").read_text()), folder.parent / "attempts.jsonl"
    with open(HERE / "work" / "gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one timing at a time
        past = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        number = sum(a["agent"] == folder.name for a in past) + 1
        if number > job["tries"]:
            return "No tries left. Write lesson.md and stop."
        copy = folder.parent / "attempts" / f"{folder.name}_{number}.py"
        copy.parent.mkdir(exist_ok=True)
        shutil.copy(folder / "new_pass.py", copy)
        command = [sys.executable, __file__, "test", str(copy)]
        environment = os.environ | {"DEV": job["chip"], "CACHELEVEL": "0"}
        try:
            done = subprocess.run(
                command, cwd=HERE, env=environment, capture_output=True, text=True, timeout=540
            )
            output = done.stdout + done.stderr[-3000:]
        except subprocess.TimeoutExpired:
            output = "Stopped after 9 minutes."
        lines = [x for x in output.splitlines() if not x.startswith("compiling")]
        found = [json.loads(x[7:]) for x in lines if x.startswith("RESULT ")]
        speedups = found[0] if found else {}
        average = math.exp(sum(map(math.log, speedups.values())) / len(speedups)) if found else None
        good = bool(found) and average >= WORTH_IT and min(speedups.values()) >= TOO_SLOW
        idea = (folder / "idea.txt").read_text(encoding="utf-8").strip().splitlines()[0]
        record = dict(agent=folder.name, number=number, chip=job["chip"], idea=idea, good=good)
        record |= dict(speedup=average, programs=speedups, file=copy.name)
        record |= dict(time=time.strftime("%Y-%m-%d %H:%M:%S %z"))
        record["problem"] = None if found else "\n".join(lines)[-1500:]
        with open(log, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
    text = "\n".join(x for x in lines if not x.startswith("RESULT "))[-4000:]
    left = f"{job['tries'] - number} tries left."
    if not found:
        return f"{text}\nFAILED. {left}"
    rule = "" if good else f" Not worth keeping: needs {WORTH_IT}x and nothing below {TOO_SLOW}x."
    return f"{text}\n{average:.3f}x on average.{rule} {left}"


def keep(folder, name):
    log = (folder.parent / "attempts.jsonl").read_text().splitlines()
    mine = [a for a in map(json.loads, log) if a["agent"] == folder.name and a["good"]]
    best = max(mine, key=lambda a: a["speedup"])
    number = len(list((HERE / "passes").glob("*.py"))) + 1
    target = HERE / "passes" / f"p{number}_{name}.py"
    shutil.copy(folder.parent / "attempts" / best["file"], target)
    print(f"Saved {target.name}, {best['speedup']:.3f}x: {best['idea']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("start")
    s.add_argument("chip", choices=list(CHIPS))
    s.add_argument("--name", required=True)
    s.add_argument("--angle", action="append", help="what an agent should look at, one per agent")
    s.add_argument("--tries", type=int, default=5)
    commands.add_parser("try").add_argument("folder", type=Path)
    commands.add_parser("test").add_argument("path")
    s = commands.add_parser("keep")
    s.add_argument("folder", type=Path)
    s.add_argument("name")
    a = parser.parse_args()
    if a.command == "start":
        start(a.chip, a.name, a.angle or ANGLES, a.tries)
    elif a.command == "try":
        print(attempt(a.folder.resolve()))
    elif a.command == "test":
        test(a.path)
    else:
        keep(a.folder.resolve(), a.name)
