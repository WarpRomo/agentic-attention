"""Run many checks in a few processes at once. The same for every compiler.

Each compiler's checks.py says what is checked and how. This splits the checks, keeps going if one
of them crashes, and collects what is wrong.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import NamedTuple

import numpy as np

MOST_ALONE = 20  # so many checks run once more by themselves. With more, something else is wrong
ALONE = 600  # seconds for each of them
SKIPPED = "SKIPPED  "
WHY = ": it crashes without passes too: "


class Checked(NamedTuple):
    """What came out of all the checks for one chip."""

    count: int  # how many ran
    wrong: list  # what is wrong, one text per check
    skipped: list = []  # the names of those that this chip can't run, which we knew
    waiting: list = []  # those that should have run and couldn't. Then nobody can say "all right"


class PlainCrashed(Exception):
    """This program doesn't run on this chip, even without passes. No pass is to blame."""


def one_part(checks, compare, part=1, parts=1):
    """Yields (name, what is wrong or None) for one part of the checks. Or part is the name of one.

    checks: (name, program, a function that makes its inputs, is rounding noisy)"""
    for i, (name, *check) in enumerate(checks):
        if part == name if isinstance(part, str) else i % parts == part - 1:
            print(f"NOW    {name}", flush=True)  # so we know which one it was if this gets stuck
            try:
                yield name, compare(*check)
            except PlainCrashed as problem:
                said = " ".join(str(problem).split())
                print(f"{SKIPPED}{name}{WHY}{said}", flush=True)
            except Exception as problem:  # noqa: BLE001, a pass broke the compiler or the GPU code
                said = str(problem)
                said = said if len(said) < 500 else f"{said[:250]} ... {said[-250:]}"
                text = f"{type(problem).__name__}{where(problem)}: {said}"
                yield name, f"it crashed with {text}"


def where(problem):
    """The last line of a pass that a crash went through, if any."""
    steps = traceback.walk_tb(problem.__traceback__)
    ours = [(f, line) for f, line in steps if isinstance(f.f_globals.get("CHIPS"), tuple)]
    return f" in {Path(ours[-1][0].f_code.co_filename).name}, line {ours[-1][1]}" if ours else ""


def so_far(output):
    """What a process wrote into a file up to now. A seek would also move the place it writes to."""
    return os.pread(output.fileno(), os.fstat(output.fileno()).st_size, 0).decode(errors="replace")


def in_parallel(
    script, device, passes, randoms, seed, parts=4, held_out=False, enough=None, known=()
):
    """Every check, split over a few processes. Returns a Checked.

    With enough=8 it stops once that many are wrong. A check that can't run without passes either
    runs once more by itself, because it may only have missed some memory. known: the names of
    those that this chip can't run at all.
    """
    command = [sys.executable, script, "--passes", str(passes), "--random", str(randoms)]
    command += ["--seed", str(seed)] + ["--held-out"] * held_out
    env, started = os.environ | {"DEV": device}, []
    for part in range(1, parts + 1):
        # Into a file, because a full pipe would make the process wait.
        output = tempfile.TemporaryFile("w+", encoding="utf-8")  # noqa: SIM115
        process = subprocess.Popen(
            [*command, "--part", f"{part}/{parts}"], env=env, stdout=output, stderr=output
        )
        started.append((process, output))
    count, problems, end, stopped = 0, [], time.time() + 300 + 5 * randoms, False
    skipped = []
    while any(process.poll() is None for process, _ in started) and time.time() < end:
        time.sleep(0.5)
        if enough and sum(so_far(output).count("WRONG  ") for _, output in started) >= enough:
            stopped = True
            break
    for process, output in started:
        process.kill()
        process.wait()
        found = so_far(output).splitlines()
        problems += [x.removeprefix("WRONG  ") for x in found if x.startswith("WRONG  ")]
        skipped += [x for x in found if x.startswith(SKIPPED)]
        done = [x for x in found if x.startswith("CHECKED ")]
        if done:
            count += int(done[0].split()[1])
        elif not stopped:
            at = [x.removeprefix("NOW    ") for x in found if x.startswith("NOW    ")][-1:]
            text = "\n".join(x for x in found[-15:] if not x.startswith("NOW    "))
            problems.append(f"The checks got stuck or crashed at: {''.join(at)}\n{text}")
    names = [x.removeprefix(SKIPPED).split(WHY)[0] for x in skipped]
    waiting = [x for x in names if x not in known]
    if stopped or not waiting or len(waiting) > MOST_ALONE:
        return Checked(count, problems, [x for x in names if x in known], waiting)
    still = []
    for name in waiting:
        alone = [*command, "--name", name]
        try:
            done = subprocess.run(alone, env=env, capture_output=True, text=True, timeout=ALONE)
            found = done.stdout.splitlines()
        except subprocess.TimeoutExpired:
            found = []
        problems += [x.removeprefix("WRONG  ") for x in found if x.startswith("WRONG  ")]
        ended = [x for x in found if x.startswith("CHECKED ") and x.split()[1] != "0"]
        if ended and not any(x.startswith(SKIPPED) for x in found):
            count += 1
        else:
            still.append(name)
    return Checked(count, problems, [x for x in names if x in known], still)


def command_line(about, run, device):
    """What `python checks.py` does. run(passes, held_out, randoms, seed, part, parts) yields
    (name, what is wrong or None)."""
    parser = argparse.ArgumentParser(
        description=about, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--passes", help="a folder of passes. Default: passes/")
    parser.add_argument("--random", type=int, default=40, help="how many random programs")
    parser.add_argument("--seed", type=int, default=0, help="the first random program's number")
    parser.add_argument("--part", default="1/1", help="2/4 does the second quarter")
    parser.add_argument("--name", help="only the check with this name")
    parser.add_argument("--held-out", action="store_true", help="the programs agents never get")
    a = parser.parse_args()
    np.seterr(invalid="ignore")
    part, parts = (a.name, 1) if a.name else map(int, a.part.split("/"))
    count, failed = 0, 0
    for name, problem in run(a.passes, a.held_out, a.random, a.seed, part, parts):
        count, failed = count + 1, failed + bool(problem)
        if problem:
            print(f"WRONG  {name}: {problem}", flush=True)
    print(f"CHECKED {count} on {device}, {failed} wrong")
    raise SystemExit(failed > 0)
